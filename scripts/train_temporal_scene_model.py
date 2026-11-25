"""Train and compare shared vision and rollout history on paired Stage II data."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from webar_bbo.temporal_scene_model import build_torch_temporal_scene_model

ARMS = (
    ("fused_gru", True, True),
    ("fused_static", True, False),
    ("features_gru", False, True),
    ("features_static", False, False),
)
SEQUENCE_KEYS = ("params", "stages", "margin", "stage_pass", "success", "valid")


def load_dataset(directory: Path, manifest: dict) -> dict[str, dict[str, torch.Tensor]]:
    grouped = defaultdict(list)
    for entry in manifest["scenes"]:
        with np.load(directory / entry["asset"], allow_pickle=False) as data:
            grouped[entry["split"]].append(dict(data))
    dataset = {}
    for split, scenes in grouped.items():
        cols = {key: np.stack([scene[key] for scene in scenes]) for key in ("rgb", "features", *SEQUENCE_KEYS)}
        max_clicks = max(len(scene["click_meta"]) for scene in scenes)
        click_counts = np.asarray([len(scene["click_meta"]) for scene in scenes])
        cols["click_mask"] = np.arange(max_clicks) < click_counts[:, None]
        for key in ("click_meta", "click_targets"):
            cols[key] = np.stack([
                np.pad(scene[key], ((0, max_clicks - len(scene[key])), (0, 0))) for scene in scenes
            ])
        dataset[split] = {key: torch.from_numpy(value) for key, value in cols.items()}
    return dataset


def batch_to_device(split: dict, indexes: torch.Tensor, device: torch.device) -> dict:
    return {key: value[indexes].to(device) for key, value in split.items()}


def predict(model: Any, batch: dict, *, rgb_enabled: bool, history: str) -> dict:
    rgb = batch["rgb"].permute(0, 3, 1, 2).float() / 255.0
    if not rgb_enabled:
        rgb = torch.zeros_like(rgb)
    scene = model.encode(rgb, batch["features"])
    click = model.predict_grounding(
        scene[:, None, :].expand(-1, batch["click_meta"].shape[1], -1), batch["click_meta"],
    )
    count = batch["params"].shape[1]
    state = model.initial_state(scene)
    means, logvars = [], []
    evidence = batch
    if history == "other_scenes":
        evidence = {key: batch[key].roll(1, dims=0) for key in ("params", "margin", "stages", "valid")}
    for step in range(count):
        params = batch["params"][:, step]
        clock = torch.full_like(params[:, :1], step / max(1, count - 1))
        mu, lv = model.predict_physics(scene, state, params, clock)
        means.append(mu)
        logvars.append(lv)
        if history != "none" and step + 1 < count:
            # The current rollout is scored before it is available as evidence.
            updated = model.observe(
                scene, state, evidence["params"][:, step], evidence["margin"][:, step], evidence["stages"][:, step],
            )
            state = torch.where(evidence["valid"][:, step, None], updated, state)
    mu, lv = torch.stack(means, dim=1), torch.stack(logvars, dim=1)
    p_stage = torch.special.ndtr(mu * torch.exp(-0.5 * lv)).clamp(1e-6, 1.0 - 1e-6)
    return {
        "mu": mu, "lv": lv, "p_stage": p_stage, "p_success": p_stage.prod(dim=-1),
        "height_mm": 80 + 40 * click[..., 0], "drift_logit": click[..., 1],
        "abs_error_mm": 20 * F.softplus(click[..., 2]),
    }


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, values, 0.0).sum() / mask.sum().clamp_min(1)


def loss(batch: dict, pred: dict) -> torch.Tensor:
    var = pred["lv"].exp()
    nll = F.gaussian_nll_loss(pred["mu"], batch["margin"], var, reduction="none")
    bce = F.binary_cross_entropy(pred["p_stage"], batch["stage_pass"], reduction="none")
    physics = _masked_mean(nll + 0.25 * bce, batch["stages"])

    target_h, drift, abs_err = batch["click_targets"].unbind(dim=-1)
    height = F.smooth_l1_loss(pred["height_mm"] / 40, target_h / 40, reduction="none")
    drift_bce = F.binary_cross_entropy_with_logits(pred["drift_logit"], drift, reduction="none")
    error = F.smooth_l1_loss(pred["abs_error_mm"] / 20, abs_err / 20, reduction="none")
    return physics + 0.5 * _masked_mean(height + drift_bce + error, batch["click_mask"])


def _auroc(labels: torch.Tensor, scores: torch.Tensor) -> float | None:
    y = labels.cpu().numpy()
    x = scores.cpu().numpy()
    pos = float(y.sum())
    neg = y.size - pos
    if min(pos, neg) <= 0:
        return None
    _, indexes, counts = np.unique(x, return_inverse=True, return_counts=True)
    ranks = counts.cumsum() - (counts - 1) / 2
    return float((ranks[indexes] @ y - pos * (pos + 1) / 2) / (pos * neg))


def metrics(batch: dict, pred: dict) -> dict:
    time = slice(1, None)
    stages, valid = batch["stages"][:, time], batch["valid"][:, time]
    p_stage, p_success = pred["p_stage"][:, time], pred["p_success"][:, time]
    margin_mae = (pred["mu"][:, time] - batch["margin"][:, time]).abs()
    stage_brier = (p_stage - batch["stage_pass"][:, time]).square()
    target_h, drift, abs_err = batch["click_targets"].unbind(dim=-1)
    clicks = batch["click_mask"]
    return {
        "observed_stages_after_first": int(stages.sum()),
        "rollouts_after_first": int(valid.sum()),
        "margin_mae_after_first": float(_masked_mean(margin_mae, stages)),
        "stage_brier_after_first": float(_masked_mean(stage_brier, stages)),
        "joint_success_brier_after_first": float(
            _masked_mean((p_success - batch["success"][:, time]).square(), valid)
        ),
        "joint_success_auroc_after_first": _auroc(batch["success"][:, time][valid], p_success[valid]),
        "clicks": int(clicks.sum()),
        "height_mae_mm": float(_masked_mean((pred["height_mm"] - target_h).abs(), clicks)),
        "system_height_mae_mm": float(_masked_mean((batch["click_meta"][..., -1] * 150 - target_h).abs(), clicks)),
        "drift_auroc": _auroc(drift[clicks], pred["drift_logit"][clicks]),
        "drift_brier": float(_masked_mean((pred["drift_logit"].sigmoid() - drift).square(), clicks)),
        "abs_error_mae_mm": float(_masked_mean((pred["abs_error_mm"] - abs_err).abs(), clicks)),
    }


@torch.no_grad()
def evaluate(model: Any, batch: dict, rgb_enabled: bool, recurrent: bool) -> dict:
    count = batch["params"].shape[1]
    rng = torch.Generator().manual_seed(7201)
    order = torch.randperm(count, generator=rng).to(batch["params"].device)
    shuffled = {key: value[:, order] if key in SEQUENCE_KEYS else value for key, value in batch.items()}
    history = "matched" if recurrent else "none"
    report = {
        "archived": metrics(batch, predict(model, batch, rgb_enabled=rgb_enabled, history=history)),
        "shuffled_order": metrics(shuffled, predict(model, shuffled, rgb_enabled=rgb_enabled, history=history)),
    }
    if recurrent:
        for probe in ("none", "other_scenes"):
            report[probe] = metrics(batch, predict(model, batch, rgb_enabled=rgb_enabled, history=probe))
    return report


def train_model(dataset: dict, args: argparse.Namespace, arm: tuple, seed: int, device: torch.device) -> dict:
    name, rgb_enabled, recurrent = arm
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    model = build_torch_temporal_scene_model(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    data = dataset["train"]
    val = batch_to_device(dataset["val"], torch.arange(len(dataset["val"]["rgb"])), device)
    history = "matched" if recurrent else "none"
    best_loss = float("inf")
    best_state = {}
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indexes in torch.randperm(len(data["rgb"]), generator=rng).split(args.batch_size):
            batch = batch_to_device(data, indexes, device)
            pred = predict(model, batch, rgb_enabled=rgb_enabled, history=history)
            training_loss = loss(batch, pred)
            optimizer.zero_grad(set_to_none=True)
            training_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss(val, predict(model, val, rgb_enabled=rgb_enabled, history=history)))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    if not best_state:
        raise RuntimeError(f"Non-finite validation objective for {name}, seed {seed}")
    model.load_state_dict(best_state)
    test = batch_to_device(dataset["ood_test"], torch.arange(len(dataset["ood_test"]["rgb"])), device)
    checkpoint = f"{name}_s{seed}.pt"
    torch.save({
        "state_dict": best_state, "latent_dim": args.latent_dim, "rgb_enabled": rgb_enabled, "recurrent": recurrent,
    }, args.out_dir / checkpoint)
    result = {
        "arm": name, "seed": seed, "best_epoch": best_epoch, "val_loss": best_loss, "checkpoint": checkpoint,
        "val": evaluate(model, val, rgb_enabled, recurrent), "ood_test": evaluate(model, test, rgb_enabled, recurrent),
    }
    print(
        f"{name} seed={seed} best_epoch={best_epoch} "
        f"OOD stage Brier={result['ood_test']['archived']['stage_brier_after_first']:.5f}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 37, 57])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.latent_dim) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive training dimensions and unique seeds")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text())
    dataset = load_dataset(args.dataset_dir, manifest)
    results = [train_model(dataset, args, arm, seed, device) for arm in ARMS for seed in args.seeds]
    summary = {}
    for name, _, _ in ARMS:
        group = [row["ood_test"] for row in results if row["arm"] == name]
        summary[name] = {}
        for condition in group[0]:
            summary[name][condition] = {
                metric: mean(values) if (values := [
                    row[condition][metric] for row in group if row[condition][metric] is not None
                ]) else None
                for metric in group[0][condition]
            }
    report = {
        "source": {key: value for key, value in manifest.items() if key != "scenes"},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "epochs": args.epochs, "batch_size": args.batch_size, "training_seeds": args.seeds,
        "scenes_by_split": {split: len(data["rgb"]) for split, data in dataset.items()},
        "seeds_by_split": {split: len({row["env_seed"] for row in manifest["scenes"] if row["split"] == split})
                           for split in dataset},
        "mean_ood_metrics_across_training_seeds": summary,
        "runs": results,
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
