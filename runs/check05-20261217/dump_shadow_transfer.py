#!/usr/bin/env python3
"""Produce an episode dump for the Shadow-Tube-Insert transfer set.

Reuses the frozen pipeline of eval_v2_comprehensive.py verbatim: crops, view-specific
temperatures and the shared _record_episode_dump / _write_episode_dump machinery, so
the Shadow dump has exactly the schema the offline evaluators already consume.

The method is frozen: the same checkpoint, the same temperatures, the same channel
estimate. Only the domain changes (UR5e + Shadow hand, 320x240 sensors, lab3 scene).
The LEFT camera exists in this domain and is never read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v2_comprehensive as ev  # noqa: E402


def main() -> None:
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    manifest = Path(args["--manifest"])
    ckpt_path = Path(args["--ckpt"])
    cal_path = Path(args["--cal"])
    out = Path(args["--out"])

    cal = json.loads(cal_path.read_text())
    t_f = float(cal["val_front_only_temperature"])
    t_b = float(cal["val_back_only_temperature"])
    cfg = json.loads(Path(args["--cfg"]).read_text())
    cfg = cfg.get("frozen_params", cfg)

    eps = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    print(f"[shadow] episodes={len(eps)}  split={sorted({e['split'] for e in eps})}")
    print(f"[shadow] frozen T_front={t_f:.5f}  T_back={t_b:.5f}  eps_back={cfg['obs_error_rate_val']}")

    device = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ev.SlotOccupancyNet(pretrained_backbone=False, hidden_dim=128).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    cache = ev._extract_cache(eps)
    ev._attach_split_logits_and_probs(cache, model, device, t_f, t_b)
    # The left camera is present in this domain; record whether it was ever consulted.
    read_left = sum(1 for ep in eps if "left" in json.dumps(ep.get("post_release", {}).get("front_img", "")))
    print(f"[shadow] left-camera reads = {read_left} (expected 0)")

    for it in cache:
        ev._record_episode_dump(it, cfg)
    n = ev._write_episode_dump(out)
    print(f"[shadow] wrote {n} records -> {out}")


if __name__ == "__main__":
    main()
