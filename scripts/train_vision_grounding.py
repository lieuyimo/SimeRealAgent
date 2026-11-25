"""Train the Dual-Head 2D->3D Grasp Height & Spatial Drift Grounding Model on 3D rendered views."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any

from webar_bbo.vision_grounding import (
    PortableVisionGroundingModel,
    build_torch_dual_head_grounding_net,
    export_torch_vision_grounding_to_npz,
    metadata_vector_from_sample,
)
from webar_bbo.virtual_space import assert_split_seed_valid


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "datasets" / "pilot_3k_2k" / "vision_samples.jsonl"
DEFAULT_OUT = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models"


def _load_image_chw(path: Path) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype("float32") / 255.0
    else:
        from PIL import Image  # type: ignore[import-not-found]

        arr = np.asarray(Image.open(path).convert("RGB"), dtype="float32") / 255.0
    return arr.transpose(2, 0, 1)


def _binary_auroc(labels: list[float], scores: list[float]) -> float | None:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y >= 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = sum(idx for idx, (_, y) in enumerate(pairs, start=1) if y >= 0.5)
    return round((rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg), 4)


def _build_batch(
    rows: list[dict[str, Any]],
    dataset_dir: Path,
    device: Any,
    image_cache: dict[str, Any] | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    imgs = []
    metas = []
    h_true = []
    drifted = []
    abs_err = []
    low_fn = []
    grid_cache: dict[tuple[int, int], tuple[Any, Any]] = {}
    for r in rows:
        rel = r["image_relpath"]
        if image_cache is not None and rel in image_cache:
            rgb = image_cache[rel]
        else:
            rgb = _load_image_chw(dataset_dir / rel)
            if image_cache is not None:
                image_cache[rel] = rgb
        _, h_px, w_px = rgb.shape
        if (h_px, w_px) not in grid_cache:
            grid_cache[(h_px, w_px)] = np.ogrid[:h_px, :w_px]
        yy, xx = grid_cache[(h_px, w_px)]
        sigma = max(4.0, w_px * 0.03)
        cx = float(r["u_norm"]) * max(1, w_px - 1)
        cy = float(r["v_norm"]) * max(1, h_px - 1)
        hm = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma * sigma))).astype("float32")
        img4 = np.concatenate([rgb, hm[None, :, :]], axis=0)
        imgs.append(img4)
        metas.append(metadata_vector_from_sample(r))
        h_true.append(float(r["h_true_mm"]))
        drifted.append(1.0 if r["is_drifted"] else 0.0)
        abs_err.append(float(r["abs_delta_click_mm"]))
        low_fn.append(1.0 if r.get("is_low_residual_fn") else 0.0)

    img_t = torch.tensor(np.stack(imgs, axis=0), dtype=torch.float32, device=device)
    meta_t = torch.tensor(metas, dtype=torch.float32, device=device)
    targets = {
        "h_true": torch.tensor(h_true, dtype=torch.float32, device=device),
        "is_drifted": torch.tensor(drifted, dtype=torch.float32, device=device),
        "abs_err": torch.tensor(abs_err, dtype=torch.float32, device=device),
        "low_fn": torch.tensor(low_fn, dtype=torch.float32, device=device),
    }
    return img_t, meta_t, targets


def _evaluate(
    net: Any,
    rows: list[dict[str, Any]],
    dataset_dir: Path,
    device: Any,
    image_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    if not rows:
        return {"count": 0}
    net.eval()
    h_errs: list[float] = []
    planar_errs: list[float] = []
    drift_probs: list[float] = []
    drift_labels: list[float] = []
    low_fn_total = 0
    low_fn_detected = 0

    with torch.no_grad():
        for st in range(0, len(rows), 64):
            chunk = rows[st : st + 64]
            img_t, meta_t, _ = _build_batch(chunk, dataset_dir, device, image_cache=image_cache)
            out = net(img_t, meta_t)
            hp = out["h_pred_mm"].cpu().tolist()
            dp = torch.sigmoid(out["drift_logit"]).cpu().tolist()
            for r, h_hat, p_d in zip(chunk, hp, dp):
                h_errs.append(abs(h_hat - float(r["h_true_mm"])))
                planar_errs.append(abs(float(r["h_planar_mm"]) - float(r["h_true_mm"])))
                drift_probs.append(float(p_d))
                drift_labels.append(1.0 if r["is_drifted"] else 0.0)
                if r.get("is_low_residual_fn"):
                    low_fn_total += 1
                    if p_d >= 0.5:
                        low_fn_detected += 1

    return {
        "count": len(rows),
        "h_grasp_mae_mm": round(sum(h_errs) / len(h_errs), 3),
        "planar_baseline_mae_mm": round(sum(planar_errs) / len(planar_errs), 3),
        "drift_auroc": _binary_auroc(drift_labels, drift_probs),
        "low_pnp_fn_total": low_fn_total,
        "low_pnp_fn_recall": round(low_fn_detected / low_fn_total, 4) if low_fn_total else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dual-Head 2D->3D Grounding Network.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    data_path = args.data.resolve()
    dataset_dir = data_path.parent
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "ood_test": []}
    for line in data_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        assert_split_seed_valid(row["split"], int(row["env_seed"]))
        if row["split"] in splits:
            splits[row["split"]].append(row)

    if not splits["train"]:
        raise RuntimeError(f"No vision training rows found in {data_path}")

    torch.manual_seed(args.seed)
    net = build_torch_dual_head_grounding_net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    rng = random.Random(args.seed)
    image_cache: dict[str, Any] = {}
    best_score = float("inf")
    best_epoch = args.epochs
    best_state: dict[str, Any] | None = None

    for ep in range(1, args.epochs + 1):
        net.train()
        order = list(range(len(splits["train"])))
        rng.shuffle(order)
        for st in range(0, len(order), args.batch_size):
            batch_rows = [splits["train"][i] for i in order[st : st + args.batch_size]]
            img_t, meta_t, tgt = _build_batch(batch_rows, dataset_dir, device, image_cache=image_cache)
            # Dropout PnP residual feature (p=0.45) so drift head learns image/geometry cues for low-residual FNs
            meta_in = meta_t.clone()
            drop_mask = torch.rand(meta_in.shape[0], device=device) < 0.45
            meta_in[drop_mask, 2] = 0.0
            out = net(img_t, meta_in)

            # Heteroscedastic Gaussian NLL for grasp height + weighted drift BCE + error regression
            inv_var = torch.exp(-2.0 * out["log_sigma_h"])
            loss_h = (0.5 * inv_var * ((out["h_pred_mm"] - tgt["h_true"]) / 20.0) ** 2 + out["log_sigma_h"]).mean()
            w_d = torch.where(tgt["low_fn"] > 0.5, 3.0, torch.where(tgt["is_drifted"] > 0.5, 1.5, 1.0))
            loss_d = (F.binary_cross_entropy_with_logits(out["drift_logit"], tgt["is_drifted"], reduction="none") * w_d).mean()
            loss_e = F.smooth_l1_loss(out["abs_err_mm"], tgt["abs_err"])

            loss = loss_h + 1.2 * loss_d + 0.1 * loss_e
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        if splits["val"]:
            val_ep = _evaluate(net, splits["val"], dataset_dir, device, image_cache=image_cache)
            auroc = val_ep["drift_auroc"]
            lfn_rec = val_ep["low_pnp_fn_recall"]
            score = (
                float(val_ep["h_grasp_mae_mm"])
                - (6.0 * float(auroc) if auroc is not None else 0.0)
                - (3.0 * float(lfn_rec) if lfn_rec is not None else 0.0)
            )
            if score < best_score:
                best_score = score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if ep % 5 == 0 or ep == 1 or ep == args.epochs:
                print(
                    f"[vision-train] epoch={ep}/{args.epochs} val_mae_mm={val_ep['h_grasp_mae_mm']} "
                    f"val_auroc={auroc} low_fn_rec={lfn_rec}",
                    flush=True,
                )

    if best_state is not None:
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    torch.save(net.state_dict(), out_dir / "vision_grounding.pt")
    portable_npz = export_torch_vision_grounding_to_npz(net, out_dir / "vision_grounding_portable.npz")
    net.to(device)

    # Verify exported pure-NumPy portable inference matches PyTorch forward within 1e-3
    portable_max_diff = 0.0
    check_rows = splits["val"] or splits["train"]
    if check_rows:
        import numpy as np  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]

        r0 = check_rows[0]
        p0 = dataset_dir / r0["image_relpath"]
        rgb_u8 = np.load(p0) if p0.suffix.lower() == ".npy" else np.asarray(Image.open(p0).convert("RGB"))
        img0, meta0, _ = _build_batch([r0], dataset_dir, device, image_cache=image_cache)
        net.eval()
        with torch.no_grad():
            t_out = net(img0, meta0)
            t_h = float(t_out["h_pred_mm"][0].item())
            t_p = float(torch.sigmoid(t_out["drift_logit"][0]).item())
        p_out = PortableVisionGroundingModel.from_npz_file(portable_npz).predict(rgb_u8, r0)
        portable_max_diff = round(max(abs(t_h - p_out["h_pred_mm"]), abs(t_p - p_out["p_drift"])), 5)
        if portable_max_diff >= 1e-3:
            raise AssertionError(f"Portable vision export mismatch: max_diff={portable_max_diff}")

    metrics = {
        "device": str(device),
        "best_epoch": best_epoch,
        "portable_npz": str(portable_npz),
        "portable_max_diff": portable_max_diff,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "val": _evaluate(net, splits["val"], dataset_dir, device, image_cache=image_cache),
        "ood_test": _evaluate(net, splits["ood_test"], dataset_dir, device, image_cache=image_cache),
    }
    (out_dir / "vision_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
