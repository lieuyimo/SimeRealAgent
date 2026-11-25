"""Prepare a 5-episode RoboCOIN real-video WebAR replay demo from ModelScope.

Split explicitly into network-only (--download-only) and offline sandbox (--process-only) modes:
    python3 scripts/prepare_robocoin_demo.py --download-only
    python3 scripts/prepare_robocoin_demo.py --process-only
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

from PIL import Image, ImageChops, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_REPO = "RoboCOIN/AI2_Alphabot_2_move_test_tube"
BASE_RESOLVE_URL = f"https://modelscope.cn/datasets/{DATASET_REPO}/resolve/master"
DEMO_EPISODES: tuple[int, ...] = (0, 17, 34, 51, 68)
FORMAL10_EPISODES: tuple[int, ...] = (3, 9, 14, 21, 27, 33, 40, 46, 55, 62)
LIGHTING_REGIMES: dict[int, str] = {
    0: "dark_curtain",
    17: "dark_curtain",
    34: "pale_wall",
    51: "pale_wall",
    68: "pale_wall",
}
VIEW_KEYS: tuple[tuple[str, str], ...] = (
    ("chest", "observation.images.cam_front_chest_rgb"),
    ("head", "observation.images.cam_front_head_rgb"),
)

DEFAULT_RAW_DIR = REPO_ROOT / "experiments" / "offline_video" / "robocoin"
DEFAULT_DEMO_DIR = REPO_ROOT / "experiments" / "offline_video" / "robocoin_demo"
DEFAULT_FORMAL10_DIR = REPO_ROOT / "experiments" / "offline_video" / "robocoin_formal10"

SPLIT_CONFIGS: dict[str, dict[str, Any]] = {
    "demo5": {
        "episodes": DEMO_EPISODES,
        "demo_dir": DEFAULT_DEMO_DIR,
        "split_role": "demo_pilot_5ep",
        "panel_name": "demo_replay_panel.jpg",
        "split_note": (
            "5 visually pre-screened demo episodes for offline playback UI verification; "
            "the remaining 64 episodes remain unseen for formal evaluation."
        ),
    },
    "formal10": {
        "episodes": FORMAL10_EPISODES,
        "demo_dir": DEFAULT_FORMAL10_DIR,
        "split_role": "formal_10ep_unseen",
        "panel_name": "formal10_panel.jpg",
        "split_note": (
            "10 strictly unseen formal evaluation episodes disjoint from demo5 {0,17,34,51,68}."
        ),
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dst: Path, min_bytes: int = 1024, retries: int = 2) -> str:
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return "cached"

    dst.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst.with_suffix(dst.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) WebAR-BBO-Pilot/1.0"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp, part_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 256)
            size = part_path.stat().st_size
            if size < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({size} bytes < {min_bytes}): {url}")
            part_path.replace(dst)
            return f"downloaded ({size} bytes)"
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            last_exc = exc
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {retries + 1} attempts: {last_exc}")


def run_download(raw_dir: Path = DEFAULT_RAW_DIR, episodes: tuple[int, ...] = DEMO_EPISODES) -> None:
    meta_dst = raw_dir / "meta" / "episodes.jsonl"
    meta_status = _download_file(f"{BASE_RESOLVE_URL}/meta/episodes.jsonl", meta_dst, min_bytes=500)
    print(f"[meta] episodes.jsonl: {meta_status}")

    for idx in episodes:
        for short_view, full_view in VIEW_KEYS:
            rel_path = f"videos/chunk-000/{full_view}/episode_{idx:06d}.mp4"
            dst = raw_dir / rel_path
            status = _download_file(f"{BASE_RESOLVE_URL}/{rel_path}", dst, min_bytes=100_000)
            print(f"[ep{idx:06d}:{short_view}] {status} -> {dst.name}")


def _load_episodes_meta(raw_dir: Path) -> dict[int, dict[str, Any]]:
    meta_path = raw_dir / "meta" / "episodes.jsonl"
    mapping: dict[int, dict[str, Any]] = {}
    if not meta_path.is_file():
        return mapping
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        item = json.loads(s)
        mapping[int(item["episode_index"])] = item
    return mapping


def _parse_fps(rate_str: str) -> float:
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        return float(num) / max(1.0, float(den))
    return float(rate_str)


def _ffprobe_stream(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(res.stdout)
    stream = data["streams"][0]
    fps = _parse_fps(str(stream.get("r_frame_rate", "30/1")))
    duration_sec = float(stream.get("duration") or 0.0)
    nb_frames_raw = stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw is not None else int(round(duration_sec * fps))
    return {
        "codec_name": stream.get("codec_name", "unknown"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 3),
        "nb_frames": nb_frames,
        "duration_sec": round(duration_sec if duration_sec > 0 else nb_frames / fps, 3),
    }


def _transcode_to_h264(src: Path, dst: Path, force: bool = False) -> None:
    if dst.is_file() and dst.stat().st_size > 10_000 and not force:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp_dst),
    ]
    subprocess.run(cmd, check=True)
    tmp_dst.replace(dst)


def _extract_single_frame(video_path: Path, frame_idx: int, dst_jpg: Path) -> None:
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select=eq(n\\,{frame_idx})",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(dst_jpg),
    ]
    subprocess.run(cmd, check=True)
    if not dst_jpg.is_file() or dst_jpg.stat().st_size < 1000:
        raise RuntimeError(f"Failed to extract frame {frame_idx} from {video_path}")


def _roi_l1_diff(img_a: Image.Image, img_b: Image.Image) -> float:
    w, h = img_a.size
    # Focus on the tube grasp zone (rather than high arm entry) to catch active gripper-to-tube approach
    box = (int(0.20 * w), int(0.38 * h), int(0.48 * w), int(0.78 * h))
    crop_a = img_a.crop(box).convert("RGB")
    crop_b = img_b.crop(box).convert("RGB")
    diff = ImageChops.difference(crop_a, crop_b)
    hist = diff.histogram()
    # Histogram has 3 * 256 buckets for R, G, B
    total_abs = 0
    for idx, count in enumerate(hist):
        total_abs += (idx % 256) * count
    num_vals = crop_a.width * crop_a.height * 3
    return float(total_abs) / max(1, num_vals)


def _select_canonical_frames(
    chest_h264_path: Path,
    nb_frames: int,
    override: dict[str, int] | None = None,
) -> dict[str, int]:
    pre_frame = min(30, max(10, int(round(0.05 * nb_frames))))
    post_frame = max(pre_frame + 30, max(nb_frames - 25, int(round(0.92 * nb_frames))))
    post_frame = min(post_frame, nb_frames - 1)

    if override and "pre_grasp" in override:
        pre_frame = int(override["pre_grasp"])
    if override and "post_place" in override:
        post_frame = int(override["post_place"])
    if override and "approach_grasp" in override:
        return {
            "pre_grasp": pre_frame,
            "approach_grasp": int(override["approach_grasp"]),
            "post_place": post_frame,
        }

    start_f = max(pre_frame + 15, int(round(0.28 * nb_frames)))
    end_f = min(post_frame - 15, int(round(0.54 * nb_frames)))
    candidates = list(range(start_f, end_f + 1, 10))
    if not candidates:
        candidates = [max(pre_frame + 1, int(round(0.38 * nb_frames)))]

    early_cap = int(round(0.50 * nb_frames))
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        pre_jpg = tmp_path / "pre.jpg"
        _extract_single_frame(chest_h264_path, pre_frame, pre_jpg)
        with Image.open(pre_jpg) as pre_img:
            scored: list[tuple[int, float]] = []
            for fidx in candidates:
                cand_jpg = tmp_path / f"cand_{fidx}.jpg"
                _extract_single_frame(chest_h264_path, fidx, cand_jpg)
                with Image.open(cand_jpg) as cand_img:
                    scored.append((fidx, _roi_l1_diff(pre_img, cand_img)))

    early_scored = [(f, val) for f, val in scored if f <= early_cap] or scored
    max_diff = max(val for _, val in early_scored)
    threshold = 0.88 * max_diff
    chosen = next((f for f, val in early_scored if val >= threshold), None)
    if chosen is None:
        chosen = max(early_scored, key=lambda pair: pair[1])[0]

    return {
        "pre_grasp": pre_frame,
        "approach_grasp": chosen,
        "post_place": post_frame,
    }


def _build_replay_panel(episodes_meta: list[dict[str, Any]], demo_dir: Path, out_path: Path) -> None:
    tile_w, tile_h = 320, 240
    header_h = 24
    cols = 4
    rows = len(episodes_meta)
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    col_specs = (
        ("chest", "pre_grasp", "Chest Pre-Grasp"),
        ("chest", "approach_grasp", "Chest Approach/Grasp"),
        ("chest", "post_place", "Chest Post-Place"),
        ("head", "approach_grasp", "Head Approach Verify"),
    )

    for r_idx, ep in enumerate(episodes_meta):
        y0 = r_idx * (tile_h + header_h)
        for c_idx, (view_name, moment_key, title) in enumerate(col_specs):
            x0 = c_idx * tile_w
            kf = ep["keyframes"][moment_key]
            img_path = demo_dir / kf[view_name]
            with Image.open(img_path) as im:
                tile = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            canvas.paste(tile, (x0, y0 + header_h))
            draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + header_h - 1], fill=(30, 41, 59))
            short_reg = "dark" if ep["lighting_regime"] == "dark_curtain" else "pale"
            label = (
                f"{ep['episode_id']}({short_reg}) {title} f{kf['frame']} ({kf['time_sec']:.1f}s)"
            )
            draw.text((x0 + 6, y0 + 6), label, fill=(241, 245, 249), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def _infer_lighting_regime(idx: int, pre_jpg_path: Path) -> str:
    if idx in LIGHTING_REGIMES:
        return LIGHTING_REGIMES[idx]
    with Image.open(pre_jpg_path) as im:
        gray = im.convert("L")
        top_band = gray.crop((0, 0, gray.width, max(16, int(0.30 * gray.height))))
        hist = top_band.histogram()
        total = sum(hist)
        mean_luma = sum(val * cnt for val, cnt in enumerate(hist)) / max(1, total)
        return "dark_curtain" if mean_luma < 85.0 else "pale_wall"


def run_process(
    raw_dir: Path = DEFAULT_RAW_DIR,
    demo_dir: Path = DEFAULT_DEMO_DIR,
    episodes: tuple[int, ...] = DEMO_EPISODES,
    frame_overrides: dict[str, dict[str, int]] | None = None,
    force_transcode: bool = False,
    split_role: str = "demo_pilot_5ep",
    split_note: str | None = None,
    panel_name: str = "demo_replay_panel.jpg",
) -> Path:
    meta_by_idx = _load_episodes_meta(raw_dir)
    overrides = frame_overrides or {}

    browser_dir = demo_dir / "browser_mp4"
    kf_dir = demo_dir / "keyframes"
    browser_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    episode_entries: list[dict[str, Any]] = []
    for idx in episodes:
        ep_id = f"ep{idx:06d}"
        raw_paths: dict[str, Path] = {}
        h264_paths: dict[str, Path] = {}
        sha256_raw: dict[str, str] = {}
        streams: dict[str, dict[str, Any]] = {}

        for short_view, full_view in VIEW_KEYS:
            raw_mp4 = raw_dir / "videos" / "chunk-000" / full_view / f"episode_{idx:06d}.mp4"
            if not raw_mp4.is_file():
                raise FileNotFoundError(
                    f"Missing raw MP4 {raw_mp4}; run `--download-only` first."
                )
            h264_mp4 = browser_dir / f"episode_{idx:06d}_{short_view}.mp4"
            streams[short_view] = _ffprobe_stream(raw_mp4)
            sha256_raw[short_view] = _sha256_file(raw_mp4)
            _transcode_to_h264(raw_mp4, h264_mp4, force=force_transcode)
            raw_paths[short_view] = raw_mp4
            h264_paths[short_view] = h264_mp4

        chest_info = streams["chest"]
        nb_frames = int(chest_info["nb_frames"])
        fps = float(chest_info["fps"])
        ep_override = overrides.get(str(idx)) or overrides.get(ep_id)
        chosen_frames = _select_canonical_frames(h264_paths["chest"], nb_frames, override=ep_override)

        keyframes_entry: dict[str, Any] = {}
        for moment_key, frame_idx in chosen_frames.items():
            # Clamp slightly if head stream differs by 1-2 frames
            moment_entry: dict[str, Any] = {
                "frame": int(frame_idx),
                "time_sec": round(float(frame_idx) / fps, 3),
            }
            for short_view, _ in VIEW_KEYS:
                view_frames = int(streams[short_view]["nb_frames"])
                safe_f = min(int(frame_idx), max(0, view_frames - 1))
                out_jpg = kf_dir / f"episode_{idx:06d}_{short_view}_{moment_key}.jpg"
                _extract_single_frame(h264_paths[short_view], safe_f, out_jpg)
                moment_entry[short_view] = out_jpg.relative_to(demo_dir).as_posix()
            keyframes_entry[moment_key] = moment_entry

        meta_row = meta_by_idx.get(idx, {})
        tasks = meta_row.get("tasks") or [
            "Reposition the test tube to a different slot in the test tube rack using one hand."
        ]
        lighting = _infer_lighting_regime(idx, demo_dir / keyframes_entry["pre_grasp"]["chest"])
        episode_entries.append(
            {
                "episode_id": ep_id,
                "episode_index": idx,
                "task_prompt": str(tasks[0]),
                "lighting_regime": lighting,
                "fps": fps,
                "width": int(chest_info["width"]),
                "height": int(chest_info["height"]),
                "nb_frames": nb_frames,
                "duration_sec": float(chest_info["duration_sec"]),
                "sha256_raw": sha256_raw,
                "videos": {
                    short_view: h264_paths[short_view].relative_to(demo_dir).as_posix()
                    for short_view, _ in VIEW_KEYS
                },
                "keyframes": keyframes_entry,
            }
        )
        print(
            f"[processed] {ep_id} ({lighting}): "
            f"pre={chosen_frames['pre_grasp']}, "
            f"approach={chosen_frames['approach_grasp']}, "
            f"post={chosen_frames['post_place']} / {nb_frames}"
        )

    panel_path = demo_dir / panel_name
    _build_replay_panel(episode_entries, demo_dir, panel_path)

    manifest = {
        "dataset_repo": DATASET_REPO,
        "split_role": split_role,
        "split_note": split_note or SPLIT_CONFIGS["demo5"]["split_note"],
        "source_base_url": BASE_RESOLVE_URL,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "demo_episode_count": len(episode_entries),
        "panel_image": panel_name,
        "episodes": episode_entries,
    }
    manifest_path = demo_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} and {panel_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RoboCOIN WebAR replay dataset split.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--download-only", action="store_true", help="Download raw RoboCOIN MP4s only.")
    mode_group.add_argument("--process-only", action="store_true", help="Transcode H.264 MP4s and extract frames.")
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_CONFIGS.keys()),
        default="demo5",
        help="Dataset split: demo5 (5 pilot) or formal10 (10 unseen)",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--demo-dir", type=Path, default=None)
    parser.add_argument(
        "--frame-overrides",
        default="",
        help='Optional JSON string or path overriding frame indices, e.g. \'{"17": {"approach_grasp": 210}}\'',
    )
    parser.add_argument("--force-transcode", action="store_true")
    args = parser.parse_args()

    cfg = SPLIT_CONFIGS[args.split]
    episodes = tuple(cfg["episodes"])
    target_dir = args.demo_dir if args.demo_dir is not None else Path(cfg["demo_dir"])

    if args.download_only:
        run_download(args.raw_dir, episodes)
        return

    overrides: dict[str, dict[str, int]] = {}
    if args.frame_overrides:
        candidate = Path(args.frame_overrides)
        if candidate.is_file():
            overrides = json.loads(candidate.read_text(encoding="utf-8"))
        else:
            overrides = json.loads(args.frame_overrides)
    run_process(
        raw_dir=args.raw_dir,
        demo_dir=target_dir,
        episodes=episodes,
        frame_overrides=overrides,
        force_transcode=args.force_transcode,
        split_role=str(cfg["split_role"]),
        split_note=str(cfg["split_note"]),
        panel_name=str(cfg["panel_name"]),
    )


if __name__ == "__main__":
    main()
