"""Train the Four-Stage Structured Physics World Model Ensemble (K=5) and Scalar Surrogate Ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from webar_bbo.virtual_space import SCENE_FEATURE_DIM, assert_split_seed_valid
from webar_bbo.world_model import (
    STAGE_NAMES,
    TELE_SUMMARY_DIM,
    PortableStageWorldModel,
    build_torch_scalar_surrogate_net,
    build_torch_stage_transition_net,
    compute_world_model_surprise,
    export_torch_ensemble_to_portable,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "datasets" / "pilot_3k_2k" / "physics_rollouts.jsonl"
DEFAULT_OUT = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models"


def _binary_auroc(labels: list[float], scores: list[float]) -> float | None:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y >= 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    for idx, (_, y) in enumerate(pairs, start=1):
        if y >= 0.5:
            rank_sum += float(idx)
    u_stat = rank_sum - 0.5 * n_pos * (n_pos + 1)
    return round(u_stat / (n_pos * n_neg), 4)


def _load_rows(path: Path) -> tuple[dict[str, list[dict[str, Any]]], int]:
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "ood_test": []}
    skipped_errors = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        if (row.get("eval_result") or {}).get("runtime_error") is not None:
            skipped_errors += 1
            continue
        sp = row["split"]
        assert_split_seed_valid(sp, int(row["env_seed"]))
        if sp in by_split:
            by_split[sp].append(row)
    return by_split, skipped_errors


def _make_tensors(rows: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    return {
        "scene": torch.tensor([r["scene_feat"] for r in rows], dtype=torch.float32, device=device),
        "u": torch.tensor([r["u"] for r in rows], dtype=torch.float32, device=device),
        "stage_masks": torch.tensor([r["targets"]["stage_masks"] for r in rows], dtype=torch.float32, device=device),
        "stage_margins": torch.tensor([r["targets"]["stage_margins"] for r in rows], dtype=torch.float32, device=device),
        "stage_pass": torch.tensor([r["targets"]["stage_pass"] for r in rows], dtype=torch.float32, device=device),
        "tele_vec": torch.tensor([r["targets"]["tele_vec"] for r in rows], dtype=torch.float32, device=device),
        "tele_masks": torch.tensor([r["targets"]["tele_masks"] for r in rows], dtype=torch.float32, device=device),
        "success": torch.tensor([r["targets"]["success"] for r in rows], dtype=torch.float32, device=device),
        "objective": torch.tensor([r["targets"]["objective"] for r in rows], dtype=torch.float32, device=device),
    }


def _train_stage_member(
    train_t: dict[str, Any],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: Any,
) -> Any:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    net = build_torch_stage_transition_net(scene_dim=SCENE_FEATURE_DIM).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    n = train_t["scene"].shape[0]
    rng = random.Random(seed)

    for _ in range(epochs):
        net.train()
        order = list(range(n))
        rng.shuffle(order)
        for st_idx in range(0, n, batch_size):
            b = order[st_idx : st_idx + batch_size]
            idx_t = torch.tensor(b, dtype=torch.long, device=device)
            out = net(train_t["scene"][idx_t], train_t["u"][idx_t])

            sm = train_t["stage_masks"][idx_t]
            loss_margin = (F.smooth_l1_loss(out["stage_margins"], train_t["stage_margins"][idx_t], reduction="none") * sm).sum() / (sm.sum() + 1.0)
            loss_pof = (F.binary_cross_entropy_with_logits(out["stage_logits"], train_t["stage_pass"][idx_t], reduction="none") * sm).sum() / (sm.sum() + 1.0)
            tm = train_t["tele_masks"][idx_t]
            loss_tele = (F.smooth_l1_loss(out["tele"], train_t["tele_vec"][idx_t], reduction="none") * tm).sum() / (tm.sum() + 1.0)
            loss_obj = F.smooth_l1_loss(out["objective"], train_t["objective"][idx_t])

            loss = 1.5 * loss_margin + 1.0 * loss_pof + 0.8 * loss_tele + 0.5 * loss_obj
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
    net.eval()
    return net


def _train_scalar_member(
    train_t: dict[str, Any],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: Any,
) -> Any:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    net = build_torch_scalar_surrogate_net(scene_dim=SCENE_FEATURE_DIM).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    n = train_t["scene"].shape[0]
    rng = random.Random(seed)

    for _ in range(epochs):
        net.train()
        order = list(range(n))
        rng.shuffle(order)
        for st_idx in range(0, n, batch_size):
            b = order[st_idx : st_idx + batch_size]
            idx_t = torch.tensor(b, dtype=torch.long, device=device)
            out = net(train_t["scene"][idx_t], train_t["u"][idx_t])
            loss_p = F.binary_cross_entropy_with_logits(out["joint_logit"], train_t["success"][idx_t])
            loss_o = F.smooth_l1_loss(out["objective"], train_t["objective"][idx_t])
            loss = loss_p + 0.5 * loss_o
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net


def _eval_portable(wm: PortableStageWorldModel, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    preds = [wm.predict(r["scene_feat"], r["u"]) for r in rows]
    joint_labels = [r["targets"]["success"] for r in rows]
    joint_scores = [p.joint_pof for p in preds]
    obj_errs = [abs(p.objective_mean - r["targets"]["objective"]) for p, r in zip(preds, rows)]

    stage_mae: dict[str, float] = {}
    stage_auroc: dict[str, float | None] = {}
    for idx, st in enumerate(STAGE_NAMES):
        errs = [
            abs(p.stage_margin_mean[st] - r["targets"]["stage_margins"][idx])
            for p, r in zip(preds, rows)
            if r["targets"]["stage_masks"][idx] > 0.5
        ]
        lbs = [
            r["targets"]["stage_pass"][idx]
            for r in rows
            if r["targets"]["stage_masks"][idx] > 0.5
        ]
        scs = [
            p.stage_pof[st]
            for p, r in zip(preds, rows)
            if r["targets"]["stage_masks"][idx] > 0.5
        ]
        stage_mae[st] = round(sum(errs) / max(1, len(errs)), 4)
        stage_auroc[st] = _binary_auroc(lbs, scs)

    # Evaluate Surprise diagnostic on grasp failures vs air-grasp under good nominal params
    surp_labels: list[float] = []
    surp_scores: list[float] = []
    for p, r in zip(preds, rows):
        ev = r["eval_result"]
        if not ev["success"] and ev["failed_stage"] == "grasp":
            # In simulation data without artificial drift, high WM P(grasp) means unexpected; here track calibration
            s = compute_world_model_surprise(p, success=False, failed_stage="grasp", telemetry=r.get("telemetry"))
            surp_scores.append(s["wm_p_grasp"])
            surp_labels.append(r["targets"]["stage_pass"][0])

    return {
        "count": len(rows),
        "joint_pof_auroc": _binary_auroc(joint_labels, joint_scores),
        "objective_mae": round(sum(obj_errs) / len(obj_errs), 4),
        "stage_margin_mae": stage_mae,
        "stage_pof_auroc": stage_auroc,
        "grasp_fail_samples": len(surp_scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-Stage World Model and Scalar Surrogate.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ensemble-k", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch  # type: ignore[import-not-found]

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, skipped_errors = _load_rows(args.data.resolve())
    if not splits["train"]:
        raise RuntimeError(f"No training rows found in {args.data}")

    train_t = _make_tensors(splits["train"], device=device)

    stage_members = [
        _train_stage_member(
            train_t,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + k * 101,
            device=device,
        )
        for k in range(args.ensemble_k)
    ]
    stage_portable = export_torch_ensemble_to_portable(
        stage_members,
        model_type="stage_transition_ensemble",
        meta={"train_count": len(splits["train"]), "ensemble_k": args.ensemble_k},
    )
    stage_portable.to_json_file(out_dir / "stage_wm_portable.json")
    torch.save([m.state_dict() for m in stage_members], out_dir / "stage_wm_ensemble.pt")

    scalar_members = [
        _train_scalar_member(
            train_t,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + 500 + k * 101,
            device=device,
        )
        for k in range(args.ensemble_k)
    ]
    scalar_portable = export_torch_ensemble_to_portable(
        scalar_members,
        model_type="scalar_surrogate_ensemble",
        meta={"train_count": len(splits["train"]), "ensemble_k": args.ensemble_k},
    )
    scalar_portable.to_json_file(out_dir / "scalar_wm_portable.json")

    metrics = {
        "device": str(device),
        "skipped_runtime_errors": skipped_errors,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "stage_wm": {
            "val": _eval_portable(stage_portable, splits["val"]),
            "ood_test": _eval_portable(stage_portable, splits["ood_test"]),
        },
        "scalar_wm": {
            "val": _eval_portable(scalar_portable, splits["val"]),
            "ood_test": _eval_portable(scalar_portable, splits["ood_test"]),
        },
    }
    (out_dir / "wm_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
