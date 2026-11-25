"""Summarize real RoboCOIN human WebAR annotations and render a replay verification figure.

Strictly summarizes only genuinely saved human annotations (never fabricates records).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_DIRS = {
    "demo5": REPO_ROOT / "experiments" / "offline_video" / "robocoin_demo",
    "formal10": REPO_ROOT / "experiments" / "offline_video" / "robocoin_formal10",
}


def _find_annotations_file(split_dir: Path) -> Path | None:
    for candidate_name in ("annotations_formal10.jsonl", "annotations_demo.jsonl"):
        p = split_dir / candidate_name
        if p.is_file():
            return p
    return None


def _draw_annotated_tile(
    base_img: Image.Image,
    ann: dict[str, Any],
    tile_w: int = 360,
    tile_h: int = 270,
) -> Image.Image:
    sx = tile_w / max(1, base_img.width)
    sy = tile_h / max(1, base_img.height)
    im = base_img.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(im)

    top = ann.get("barrel_top_px")
    bot = ann.get("barrel_bottom_px")
    grasp = ann.get("grasp_point_px")
    slot = ann.get("target_slot_px")

    if top and bot:
        tx, ty = top[0] * sx, top[1] * sy
        bx, by = bot[0] * sx, bot[1] * sy
        draw.line([(bx, by), (tx, ty)], fill=(56, 189, 248), width=3)
        draw.ellipse([tx - 4, ty - 4, tx + 4, ty + 4], fill=(96, 165, 250), outline=(15, 23, 42))
        draw.ellipse([bx - 4, by - 4, bx + 4, by + 4], fill=(52, 211, 153), outline=(15, 23, 42))

    if grasp:
        gx, gy = grasp[0] * sx, grasp[1] * sy
        draw.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], fill=(244, 63, 94), outline=(15, 23, 42))

    if slot:
        px, py = slot[0] * sx, slot[1] * sy
        draw.ellipse([px - 9, py - 9, px + 9, py + 9], outline=(250, 204, 21), width=2)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(250, 204, 21))

    return im


def summarize_robocoin_split(split_dir: Path) -> dict[str, Any]:
    manifest_path = split_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {split_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ep_map = {ep["episode_id"]: ep for ep in manifest.get("episodes", [])}

    ann_path = _find_annotations_file(split_dir)
    raw_rows: list[dict[str, Any]] = []
    if ann_path is not None:
        for line in ann_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                raw_rows.append(json.loads(s))

    # Keep one record per episode and view/moment. An empty save marked
    # verifiable cannot replace an earlier complete annotation.
    coordinates = ("barrel_top_px", "barrel_bottom_px", "grasp_point_px", "target_slot_px")
    selected = {}
    incomplete_count = 0
    for row in raw_rows:
        episode_id = row["episode_id"]
        view = row["view"]
        moment = row["moment"]
        if episode_id not in ep_map or moment not in ep_map[episode_id]["keyframes"]:
            raise ValueError(f"Unknown image in annotation: {episode_id}, {moment}")
        complete = all(row.get(key) is not None for key in coordinates)
        if not complete and row.get("verifiability_status") not in {"uncertain", "unverifiable"}:
            incomplete_count += 1
            continue
        selected[(episode_id, view, moment)] = row
    rows = list(selected.values())

    ep_ids = sorted({str(r.get("episode_id")) for r in rows if r.get("episode_id")})
    moment_counts: dict[str, int] = {}
    verif_counts: dict[str, int] = {}
    occ_counts: dict[str, int] = {}
    h_norms: list[float] = []
    human_secs: list[float] = []
    clicks: list[int] = []
    per_ep_moments: dict[str, dict[str, float]] = {}

    for r in rows:
        m = str(r.get("moment", "unknown"))
        v = str(r.get("verifiability_status", "unknown"))
        o = str(r.get("occlusion_flag", "unknown"))
        moment_counts[m] = moment_counts.get(m, 0) + 1
        verif_counts[v] = verif_counts.get(v, 0) + 1
        occ_counts[o] = occ_counts.get(o, 0) + 1
        if r.get("normalized_barrel_height") is not None:
            hv = float(r["normalized_barrel_height"])
            h_norms.append(hv)
            per_ep_moments.setdefault(str(r.get("episode_id")), {})[m] = hv
        if r.get("human_time_sec") is not None:
            human_secs.append(float(r["human_time_sec"]))
        if r.get("click_count") is not None:
            clicks.append(int(r["click_count"]))

    paired_pre_vs_approach = [
        round(abs(m_dict["pre_grasp"] - m_dict["approach_grasp"]), 4)
        for m_dict in per_ep_moments.values()
        if "pre_grasp" in m_dict and "approach_grasp" in m_dict
    ]

    summary: dict[str, Any] = {
        "split_role": manifest.get("split_role", "unknown"),
        "annotations_file": str(ann_path) if ann_path else None,
        "total_episodes": len(manifest.get("episodes", [])),
        "annotated_episodes_count": len(ep_ids),
        "annotated_episodes": ep_ids,
        "total_annotations": len(raw_rows),
        "analyzed_annotations": len(rows),
        "incomplete_saved_rows": incomplete_count,
        "superseded_rows": len(raw_rows) - incomplete_count - len(rows),
        "moment_counts": moment_counts,
        "verifiability_counts": verif_counts,
        "occlusion_counts": occ_counts,
        "head_verified_count": sum(1 for r in rows if bool(r.get("head_view_verified", False))),
        "h_norm_stats": {
            "count": len(h_norms),
            "mean": round(statistics.mean(h_norms), 4) if h_norms else None,
            "std": round(statistics.pstdev(h_norms), 4) if len(h_norms) >= 2 else (0.0 if h_norms else None),
            "min": round(min(h_norms), 4) if h_norms else None,
            "max": round(max(h_norms), 4) if h_norms else None,
        },
        "paired_pre_vs_approach_abs_diff": {
            "count": len(paired_pre_vs_approach),
            "mean": round(statistics.mean(paired_pre_vs_approach), 4) if paired_pre_vs_approach else None,
        },
        "mean_human_time_sec": round(statistics.mean(human_secs), 2) if human_secs else None,
        "mean_click_count": round(statistics.mean(clicks), 2) if clicks else None,
    }

    fig_path = split_dir / "replay_annotated_figure.jpg"
    tile_w, tile_h = 360, 270
    header_h = 28
    font = ImageFont.load_default()
    if rows:
        # Show the first complete observation for each background in the manifest.
        examples = {}
        for row in sorted(rows, key=lambda record: record["episode_id"]):
            if row.get("normalized_barrel_height") is not None:
                background = ep_map[row["episode_id"]].get("lighting_regime", "unspecified")
                examples.setdefault(background, row)
        shown = list(examples.values())[:2] or rows[:1]
        canvas = Image.new("RGB", (tile_w * 2, len(shown) * (tile_h + header_h)), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        for idx_r, ann in enumerate(shown):
            y0 = idx_r * (tile_h + header_h)
            ep = ep_map.get(ann["episode_id"])
            if not ep:
                continue
            moment_key = ann["moment"] if ann["moment"] in ep["keyframes"] else "pre_grasp"
            chest_path = split_dir / ep["keyframes"][moment_key]["chest"]
            head_key = "post_place" if "post_place" in ep["keyframes"] else moment_key
            head_path = split_dir / ep["keyframes"][head_key]["head"]
            with Image.open(chest_path) as cim:
                left_tile = _draw_annotated_tile(cim, ann, tile_w, tile_h)
            with Image.open(head_path) as him:
                right_tile = him.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            canvas.paste(left_tile, (0, y0 + header_h))
            canvas.paste(right_tile, (tile_w, y0 + header_h))
            draw.rectangle([0, y0, tile_w * 2 - 1, y0 + header_h - 1], fill=(30, 41, 59))
            h_txt = (
                f"{ann['normalized_barrel_height']:.3f}"
                if ann.get("normalized_barrel_height") is not None
                else "--"
            )
            lbl_l = f"{ann['episode_id']} / chest / {ann['moment']} / h = {h_txt}"
            lbl_r = f"{ann['episode_id']} / head / {head_key}"
            draw.text((8, y0 + 8), lbl_l, fill=(241, 245, 249), font=font)
            draw.text((tile_w + 8, y0 + 8), lbl_r, fill=(186, 230, 253), font=font)
        canvas.save(fig_path, quality=92)
    else:
        placeholder = Image.new("RGB", (720, 120), (15, 23, 42))
        draw = ImageDraw.Draw(placeholder)
        draw.text(
            (20, 48),
            f"RoboCOIN split '{summary['split_role']}': 0 human annotations saved yet (awaiting Pre-Grasp labeling).",
            fill=(241, 245, 249),
            font=font,
        )
        placeholder.save(fig_path, quality=90)

    summary["replay_figure"] = str(fig_path)
    out_json = split_dir / "annotation_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RoboCOIN WebAR annotations.")
    parser.add_argument("--split", choices=sorted(DEFAULT_SPLIT_DIRS.keys()), default="demo5")
    parser.add_argument("--split-dir", type=Path, default=None)
    args = parser.parse_args()
    target = args.split_dir if args.split_dir is not None else DEFAULT_SPLIT_DIRS[args.split]
    print(json.dumps(summarize_robocoin_split(target), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
