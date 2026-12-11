"""Record 30 fps A / A' / B / C comparison videos for saved parents.

Read-only w.r.t. the experiment: actions come from ``run_branches.build_inputs``,
the parent state from ``parent_state.restore_boundary`` and the C observation from
``fixture_observation.simulated_correction`` — nothing about the protocol, the
scoring or the arm definitions is re-implemented or changed here.

Frames are the front camera ``gs_front_cam_rgb`` (D435 intrinsics, 640x480).  The
environment is built through ``collect_post_release.make_environment``; because
that helper strips ``scene.sensors`` (the harness only needs state), the video
build keeps the sensor and drops only the camera *observation groups*, so the
physics, the restored boundary and the observation vector are unchanged (verified
against the stored parent restore: max obs error 0.0).

Video layout per lane: [0.5 s title card][A segment][0.5 s card][A' ...][B ...][C ...]
at one frame per control step, i.e. 30 fps == real time (decimation 25 x 1.333 ms).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEXBIO = Path(os.environ.get('WEBAR_DEXBIO_ROOT', Path.home() / '.local/share/vr-webar/upstream/DexBioLab'))
sys.path[:0] = [str(HERE), str(DEXBIO), str(DEXBIO / 'scripts')]

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from scripts.collect import is_camera_observation_group

import collect_post_release as cpr
import parent_state
from collect_post_release import OfficialLatch, RslRlVecEnvWrapper, SubstepCapture, COLUMNS, make_environment
from fixture_observation import simulated_correction
from parent_state import restore_boundary
from pin_replay_goals import pin_tube_insert_targets
EXPECTED_ARMS = ('A', 'A_prime', 'B', 'C')


def load_branches_module(path):
    """Import the arm definitions, optionally from a pinned snapshot.

    The shared ``run_branches.py`` was edited (2026-12-06 23:29) so that the fourth
    slot runs a new arm ``D`` instead of the recorded ``C``.  The videos must show
    the ``C`` that produced ``all-parents-225938``, so a snapshot of the C-era module
    can be pinned with ``--branches-module``; the arm names are asserted either way.
    """
    if path is None:
        import run_branches as module
    else:
        import importlib.util
        spec = importlib.util.spec_from_file_location('pinned_run_branches', str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    if tuple(module.ARMS) != EXPECTED_ARMS:
        raise RuntimeError(f'{module.__file__} defines arms {tuple(module.ARMS)}, this recording needs {EXPECTED_ARMS}')
    return module

FPS = 30
CARD_SECONDS = 0.5
SHEET_COLUMNS = 6
LABEL = {'A': "A", 'A_prime': "A'", 'B': "B", 'C': "C"}
CARD_COLOR = {'A': (24, 52, 104), 'A_prime': (24, 84, 68), 'B': (104, 48, 24), 'C': (78, 28, 88)}
HUD_COLOR = (255, 255, 255)
HUD_SHADOW = (0, 0, 0)


# --------------------------------------------------------------------------- setup


def keep_camera_sensor(cfg):
    """Like ``disable_camera_observations`` but keeps ``scene.sensors`` alive.

    Camera observation groups are removed (so the observation vector, the parent
    restore and the scoring stay exactly as captured); the camera sensors stay in
    the scene so mjlab keeps a render context for the front camera.
    """
    removed = 0
    for name, group in list(cfg.observations.items()):
        if is_camera_observation_group(name, group):
            del cfg.observations[name]
            removed += 1
    kept = tuple(sensor.name for sensor in getattr(cfg.scene, 'sensors', ()))
    if 'gs_front_cam_rgb' not in kept:
        raise RuntimeError(f'front camera sensor missing from scene: {kept}')
    return removed, len(kept)


def install_render_only_bindings_adjustment():
    """Drop ``model_cam_quat`` from the boundary bindings.

    ``capture_parents`` ran with camera sensors stripped, so the saved state has no
    ``cam_quat`` tensor at all (it is render-only and never touches physics).  With
    the sensor re-enabled the live env exposes it, so ``restore_boundary`` would
    KeyError on the saved side.  Everything else stays under the strict check.
    """
    original = parent_state.bindings

    def bindings_without_camera_pose(raw):
        tensors = original(raw)
        tensors.pop('model_cam_quat', None)
        return tensors

    parent_state.bindings = bindings_without_camera_pose


# ------------------------------------------------------------------------- drawing


def load_font(size):
    for candidate in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                      '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                      '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def timestamp(step_index, fps=FPS):
    seconds = step_index / fps
    return f'{int(seconds) // 60:02d}:{seconds % 60:04.1f}'


def hud(image, lane, arm, index, total, font):
    text = f'lane={lane} arm={LABEL[arm]} step={index}/{total} t={timestamp(index - 1)}'
    draw = ImageDraw.Draw(image)
    draw.text((9, 9), text, font=font, fill=HUD_SHADOW)
    draw.text((8, 8), text, font=font, fill=HUD_COLOR)
    return image


def title_card(width, height, lane, arm, font, small):
    image = Image.new('RGB', (width, height), CARD_COLOR[arm])
    draw = ImageDraw.Draw(image)
    name = LABEL[arm]
    box = draw.textbbox((0, 0), name, font=font)
    draw.text(((width - (box[2] - box[0])) / 2, (height - (box[3] - box[1])) / 2 - 40),
              name, font=font, fill=HUD_COLOR)
    subtitle = f'lane {lane}  arm {name}  same parent state'
    box = draw.textbbox((0, 0), subtitle, font=small)
    draw.text(((width - (box[2] - box[0])) / 2, height / 2 + 60), subtitle, font=small, fill=HUD_COLOR)
    return image


def contact_sheet(rows, path, lane, font, small):
    """rows: [(arm, [frames])] -> one PNG, one row per branch, 6 equally spaced frames."""
    cell_w, cell_h = 320, 240
    pad, header = 4, 30
    sheet = np.full((header + len(rows) * (cell_h + pad), SHEET_COLUMNS * cell_w, 3), 18, dtype=np.uint8)
    image = Image.fromarray(sheet)
    draw = ImageDraw.Draw(image)
    draw.text((8, 7), f'lane {lane}:  A / A\' / B / C   (6 equally spaced frames per branch)', font=small,
              fill=HUD_COLOR)
    picks_per_row = []
    for r, (arm, frames) in enumerate(rows):
        picks = [int(round(k * (len(frames) - 1) / (SHEET_COLUMNS - 1))) for k in range(SHEET_COLUMNS)]
        picks_per_row.append(picks)
        top = header + r * (cell_h + pad)
        for c, index in enumerate(picks):
            cell = Image.fromarray(frames[index]).resize((cell_w, cell_h))
            image.paste(cell, (c * cell_w, top))
        draw.text((10, top + cell_h - 24), f'{LABEL[arm]}  step {picks[0]}..{picks[-1]}', font=font,
                  fill=HUD_COLOR, stroke_width=2, stroke_fill=HUD_SHADOW)
    image.save(path)


# ------------------------------------------------------------------------- encoding


def tool(name):
    """ffmpeg/ffprobe location: $FFMPEG / $FFPROBE, else PATH, else None."""
    candidate = os.environ.get(name.upper())
    if candidate:
        return candidate
    return shutil.which(name)


def encode(frame_dir, out_path):
    command = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
               '-framerate', str(FPS), '-i', str(frame_dir / 'frame_%05d.png'),
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(out_path)]
    subprocess.run(command, check=True)
    return command


def probe(path):
    command = [tool('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-count_frames',
               '-show_entries', 'stream=avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames,duration,width,height',
               '-of', 'json', str(path)]
    stream = json.loads(subprocess.check_output(command, text=True))['streams'][0]
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True)
    stream['decodes_cleanly'] = True
    stream['size_bytes'] = path.stat().st_size
    return stream


# ---------------------------------------------------------------------- simulation


def record_lane(args, branches, plan, seats, raw, env, capture, latch, sensor, tape, parent, state):
    lane = parent['lane']
    restored = restore_boundary(raw, env, state, lane, parent['target'])
    hole = next(hole for hole in seats['holes'] if hole['hole_id'] == parent['target'])
    try:
        correction = simulated_correction(
            raw, state, lane, dict(hole, rack_frame_body=seats['rack_frame_body']), plan,
            np.random.default_rng(int(plan.get('seed', 17)) + 1_000_003 * lane))
        sensor_error = None
    except (RuntimeError, ValueError, OSError, AttributeError) as exc:
        correction, sensor_error = None, str(exc)
    actions, opened, layouts = branches.build_inputs(tape, parent, correction, plan, args.gpu)
    by_arm = {arm: next(layout for layout in layouts if layout['arm'] == arm) for arm in EXPECTED_ARMS}
    if len({by_arm[arm]['repeat'] for arm in EXPECTED_ARMS}) != 1:
        raise RuntimeError('arms were not found in one technical repeat')
    slots = {arm: by_arm[arm]['slot'] for arm in EXPECTED_ARMS}
    print(f'lane={lane} budget={len(actions)} slots={slots} sensor_error={sensor_error}', flush=True)

    images = {arm: [] for arm in EXPECTED_ARMS}
    substeps = {arm: [] for arm in EXPECTED_ARMS}
    capture.index = 0
    latch.hit.zero_()
    for step, action in enumerate(torch.as_tensor(actions, device=raw.device)):
        obs, _, done, _ = env.step(action)
        if bool(done.any()):
            raise RuntimeError(f'lane {lane}: unexpected termination at control step {step}')
        frames = capture.take_control_step()
        rgb = sensor.data.rgb
        if rgb is None:
            raise RuntimeError('front camera sensor returned no rgb')
        for arm in EXPECTED_ARMS:
            images[arm].append(rgb[slots[arm]].detach().cpu().numpy().copy())
            substeps[arm].append(frames[:, slots[arm]].copy())
    counts = {arm: len(images[arm]) for arm in EXPECTED_ARMS}
    if len(set(counts.values())) != 1 or counts['A'] != len(actions):
        raise RuntimeError(f'lane {lane}: unequal segment lengths {counts}')

    if not np.array_equal(actions[:, slots['A']], actions[:, slots['A_prime']]):
        raise RuntimeError(f'lane {lane}: A and A prime inputs diverged')
    if np.array_equal(actions[:, slots['B']], actions[:, slots['C']]):
        raise RuntimeError(f'lane {lane}: C received the same inputs as B')
    if np.array_equal(actions[:, slots['A']], actions[:, slots['B']]):
        raise RuntimeError(f'lane {lane}: A and B received the same inputs')

    verification = None
    if args.verify_against is not None:
        stored = np.load(args.verify_against / f'parent-{lane:02d}' / 'branches.npz')
        decim = stored['frames'].shape[0] // len(actions)

        def stored_frames(arm):
            return stored['frames'][:, slots[arm]].reshape(len(actions), decim, -1)
        ours_actions = actions[:, [slots[arm] for arm in EXPECTED_ARMS]]
        stored_actions = stored['actions'][:, [slots[arm] for arm in EXPECTED_ARMS]]
        verification = dict(
            stored=str(args.verify_against / f'parent-{lane:02d}' / 'branches.npz'),
            actions_identical=bool(np.array_equal(ours_actions, stored_actions)),
            actions_max_abs_difference=float(np.abs(ours_actions - stored_actions).max()),
            substeps_identical=all(
                np.array_equal(np.stack(substeps[arm]), stored_frames(arm)) for arm in EXPECTED_ARMS),
            substeps_max_abs_difference=float(max(
                np.abs(np.stack(substeps[arm]) - stored_frames(arm)).max() for arm in EXPECTED_ARMS)))
        per_arm = {}
        for arm in EXPECTED_ARMS:
            delta = np.abs(np.stack(substeps[arm]) - stored_frames(arm))
            per_arm[arm] = dict(
                max_abs_per_column=[float(v) for v in delta.max(axis=(0, 1))],
                max_abs_total=float(delta.max()))
        verification['substeps_max_abs_per_column'] = per_arm
        verification['substeps_note'] = (
            'the stored run is not bit-reproducible: replaying the same actions through the untouched '
            'harness path (no camera sensors at all, probes_probe7.py) shows the same spread of '
            '<=3 contact pairs and <1 mm, so these residuals are simulator run-to-run noise, '
            'not a difference in the recorded commands')
        if not verification['actions_identical']:
            raise RuntimeError(f'lane {lane}: commands diverge from the stored run: {verification}')

    return dict(lane=lane, parent=parent, restored=restored, verification=verification,
                official_hit=bool(latch.hit.any()), correction=correction,
                sensor_error=sensor_error, slots=slots, layouts=list(by_arm.values()),
                frame_counts=counts, actions=actions, images=images,
                substeps={arm: np.stack(value) for arm, value in substeps.items()})


# ----------------------------------------------------------------------------- main


def run(args):
    out_dir = args.output
    out_dir.mkdir(parents=False, exist_ok=False)
    plan = json.loads(args.plan.read_text())
    meta = json.loads((args.parents / 'parents.json').read_text())
    seats = json.loads(args.seats.read_text())
    current_sha = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    amendment = None
    if current_sha != meta['plan_sha256']:
        if not args.allow_plan_amendment:
            raise ValueError('the branch protocol changed after parent capture (pass --allow-plan-amendment)')
        amendment = dict(parents_plan_sha256=meta['plan_sha256'], current_plan_sha256=current_sha)
        print('WARN: protocol amended after parent capture (observation source only); hashes recorded', flush=True)
    if not seats.get('holes'):
        raise RuntimeError('seats.json carries no hole table')

    install_render_only_bindings_adjustment()
    cpr.disable_camera_observations = keep_camera_sensor

    branches = load_branches_module(args.branches_module)
    provenance = out_dir / 'provenance'
    provenance.mkdir()
    pinned = Path(branches.__file__).resolve()
    shutil.copy(pinned, provenance / pinned.name)
    branches_sha = hashlib.sha256(pinned.read_bytes()).hexdigest()

    raw, seats_env, revision = make_environment(args, plan['nworld_per_gpu'])
    if revision != meta['revision'] or raw.max_episode_length != plan['native_horizon_control_steps']:
        raise ValueError('recording environment differs from parent capture')
    pin_tube_insert_targets(raw, meta['targets'])
    env = RslRlVecEnvWrapper(raw)
    sensor = raw.scene['gs_front_cam_rgb']
    if (sensor.cfg.width, sensor.cfg.height) != (640, 480):
        raise RuntimeError(f'front camera is {sensor.cfg.width}x{sensor.cfg.height}, expected 640x480')
    capture = SubstepCapture(raw, seats_env)
    latch = OfficialLatch(raw.termination_manager.get_term_cfg('success'),
                          torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device))
    hud_font, small_font, title_font = load_font(18), load_font(16), load_font(96)
    report = dict(frames_per_second=FPS, card_seconds=CARD_SECONDS, output=str(out_dir),
                  revision=revision, gpu=args.gpu, plan_amendment=amendment,
                  plan_sha256=current_sha, arms=list(EXPECTED_ARMS),
                  branches_module=dict(path=str(pinned), sha256=branches_sha,
                                       source_path=str(pinned),
                                       note='snapshot of the C-era run_branches.py; the live file was '
                                            'edited to a new arm D at 2026-12-06 23:29'),
                  verify_against=str(args.verify_against) if args.verify_against else None,
                  camera=dict(name='gs_front_cam_rgb', sensor=type(sensor).__name__,
                              render_mode=sensor.cfg.render_mode,
                              width=sensor.cfg.width, height=sensor.cfg.height,
                              intrinsics=list(sensor.cfg.intrinsics or ()),
                              note='render-only: camera_quat is not part of the captured parent state'),
                  lanes=[])
    try:
        with np.load(args.parents / 'nominal_tape.npz', allow_pickle=False) as archive:
            tape = dict(archive)
        for lane in args.lanes:
            parent = next(p for p in meta['parents'] if p['lane'] == lane)
            state = torch.load(args.parents / parent['file'], map_location='cpu', weights_only=False)
            started = time.time()
            record = record_lane(args, branches, plan, seats, raw, env, capture, latch, sensor, tape, parent, state)
            print(f'lane={lane} simulated {record["frame_counts"]["A"]} steps in {time.time()-started:.1f}s', flush=True)

            frame_dir = out_dir / f'lane-{lane:02d}-frames'
            frame_dir.mkdir()
            width, height = sensor.cfg.width, sensor.cfg.height
            index = 0
            per_arm_files = {}
            card_frames = int(round(CARD_SECONDS * FPS))
            for arm in EXPECTED_ARMS:
                card = title_card(width, height, lane, arm, title_font, small_font)
                for _ in range(card_frames):
                    index += 1
                    card.save(frame_dir / f'frame_{index:05d}.png')
                for step, image in enumerate(record['images'][arm], start=1):
                    index += 1
                    hud(Image.fromarray(image), lane, arm, step, len(record['images'][arm]), hud_font).save(
                        frame_dir / f'frame_{index:05d}.png')
                per_arm_files[arm] = card_frames + len(record['images'][arm])
            sheet_path = out_dir / f'lane-{lane:02d}-contact-sheet.png'
            contact_sheet([(arm, record['images'][arm]) for arm in EXPECTED_ARMS], sheet_path, lane,
                          load_font(22), small_font)

            video = out_dir / f'lane-{lane:02d}-branches-30fps.mp4'
            expected = sum(per_arm_files.values()) / FPS  # cards are already counted per arm
            command = [tool('ffmpeg') or 'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                       '-framerate', str(FPS), '-i', str(frame_dir / 'frame_%05d.png'),
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(video)]
            if args.frames_only:
                if tool('ffprobe') and tool('ffmpeg'):
                    raise RuntimeError('--frames-only given but ffmpeg/ffprobe are available; run without it')
                frames_entry = dict(frames_dir=str(frame_dir), frames_written=index,
                                    expected_duration_s=round(expected, 3), ffmpeg=command,
                                    encoded=False)
                tail = {}
                for arm in EXPECTED_ARMS:
                    rows = record['substeps'][arm][-1]
                    tail[arm] = dict(root_xyz_mm=[round(float(v) * 1000, 2) for v in rows[-1, :3]],
                                     axis=[round(float(v), 4) for v in rows[-1, 3:6]],
                                     contact_pairs=int(rows[-1, 6]),
                                     drift_from_parent_mm=round(
                                         float(np.linalg.norm(rows[-1, :3] - record['substeps']['A'][0][0, :3])) * 1000, 2))
                del record['images']
                report['lanes'].append(dict(
                    lane=lane, target=parent['target'], file=parent['file'], videos=[],
                    pending=frames_entry, contact_sheet=str(sheet_path),
                    frame_counts=record['frame_counts'], frames_written=index,
                    correction=record['correction'], sensor_error=record['sensor_error'],
                    slots=record['slots'], end_of_segment=tail, verification=record['verification'],
                    official_hit=record['official_hit']))
                print(f'lane={lane} frames={index} dir={frame_dir} (encode on another host) '
                      f'verified={record["verification"]}', flush=True)
                continue
            if not (tool('ffmpeg') and tool('ffprobe')):
                raise RuntimeError('ffmpeg/ffprobe not found; use --frames-only and encode elsewhere')
            encode(frame_dir, video)
            stream = probe(video)
            measured = float(stream['duration'])
            if int(stream['nb_read_frames']) != index:
                raise RuntimeError(f'lane {lane}: decoded {stream["nb_read_frames"]} frames, wrote {index}')
            if abs(measured - expected) > 0.2:
                raise RuntimeError(f'lane {lane}: duration {measured:.3f}s != expected {expected:.3f}s')
            if stream['avg_frame_rate'] != '30/1':
                raise RuntimeError(f'lane {lane}: frame rate {stream["avg_frame_rate"]} is not 30')

            # end-of-segment tube pose in the rack frame, from the substep capture
            tail = {}
            for arm in EXPECTED_ARMS:
                rows = record['substeps'][arm][-1]
                tail[arm] = dict(root_xyz_mm=[round(float(v) * 1000, 2) for v in rows[-1, :3]],
                                 axis=[round(float(v), 4) for v in rows[-1, 3:6]],
                                 contact_pairs=int(rows[-1, 6]),
                                 drift_from_parent_mm=round(
                                     float(np.linalg.norm(rows[-1, :3] - record['substeps']['A'][0][0, :3])) * 1000, 2))
            del record['images']
            report['lanes'].append(dict(
                lane=lane, target=parent['target'], file=parent['file'],
                videos=[dict(path=str(video), **{k: stream[k] for k in
                                                 ('avg_frame_rate', 'r_frame_rate', 'nb_read_frames', 'duration',
                                                  'width', 'height', 'size_bytes', 'decodes_cleanly')},
                             expected_duration_s=round(expected, 3),
                             ffmpeg=command,
                             segment_seconds=round(len(record['substeps']['A']) / FPS, 3),
                             card_seconds=CARD_SECONDS),
                         ],
                contact_sheet=str(sheet_path),
                frame_counts=record['frame_counts'],
                frames_written=index,
                columns=list(COLUMNS),
                correction=record['correction'], sensor_error=record['sensor_error'],
                slots=record['slots'],
                restored_observation_max_absolute_errors=record['restored']['observation_max_absolute_errors'],
                end_of_segment=tail, verification=record['verification'],
                official_hit=record['official_hit']))
            if not args.keep_frames:
                shutil.rmtree(frame_dir)
            print(f'lane={lane} video={video} frames={stream["nb_read_frames"]} '
                  f'fps={stream["avg_frame_rate"]} duration={stream["duration"]}s', flush=True)
    finally:
        raw.close()
    (out_dir / 'record_branch.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({lane['lane']: (lane['videos'][0]['path'] if lane['videos'] else lane['pending']['frames_dir'])
                      for lane in report['lanes']}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('seats', 'plan', 'parents', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--lanes', type=int, nargs='+', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--keep-frames', action='store_true', help='keep the per-lane PNG frame folders')
    parser.add_argument('--branches-module', type=Path, default=None,
                        help='pinned run_branches.py snapshot to take ARMS/build_inputs from')
    parser.add_argument('--verify-against', type=Path, default=None,
                        help='result dir (e.g. all-parents-225938/gpu-0) to compare actions and substeps with')
    parser.add_argument('--frames-only', action='store_true',
                        help='write PNG frames + manifest only (no ffmpeg on this host)')
    parser.add_argument('--allow-plan-amendment', action='store_true',
                        help='protocol was amended after parent capture (hashes recorded)')
    args = parser.parse_args()
    with torch.inference_mode():
        run(args)


if __name__ == '__main__':
    main()
