"""Verify the upstream AutoBio mani_* expert and terminal check for each fixture."""

from __future__ import annotations

import argparse
from contextlib import chdir
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


EXPERTS = {
    "centrifuge_5430": "Centrifuge5430Manipulate",
    "centrifuge_5910": "Centrifuge5910Manipulate",
    "centrifuge_mini": "CentrifugeMiniManipulate",
    "pipette": "Pipette",
    "thermal_cycler": "ThermalCyclerManipulate",
    "thermal_mixer": "ThermalMixerManipulate",
    "vortex_mixer": "VortexMixerManipulate",
}


class ReferenceRecorder:
    """Keep the upstream recorder callbacks without saving simulation state at every step."""

    def __init__(self, directory: str, observe=None) -> None:
        self.directory = directory
        self.observe = observe

    def record(self, _info) -> None:
        if self.observe is not None:
            self.observe()

    def finish(self) -> None:
        pass

    def within_save_dir(self):
        return chdir(self.directory)


def measure_lid(expert) -> dict:
    instrument = expert.instrument
    # The equality's constant in the MJCF is the model's closed hinge angle.
    locked_angle = float(expert.model.eq_data[instrument.lid_lock, 0])
    angle = float(expert.data.qpos[instrument.lid_qposadr])
    return {
        "lid_angle_rad": angle, "closed_angle_rad": locked_angle,
        "lid_error_rad": abs(angle - locked_angle),
        "lock_active": bool(expert.data.eq_active[instrument.lid_lock]),
    }


def probe(autobio: Path, task: str, seed: int) -> dict:
    autobio = autobio.resolve()
    os.chdir(autobio)
    if str(autobio) not in sys.path:
        sys.path.insert(0, str(autobio))
    module = importlib.import_module(f"mani_{task}")
    task_cls = getattr(module, EXPERTS[task])
    expert = task_cls.Expert(task_cls.load())
    expert.reset(seed)
    lid_task = task in ("centrifuge_5430", "centrifuge_5910", "centrifuge_mini")
    initial = measure_lid(expert) if lid_task else None
    start = perf_counter()
    with TemporaryDirectory(prefix="autobio-reference-") as recording_dir:
        if task in ("centrifuge_5910", "pipette", "thermal_mixer"):
            expert.serializer = ReferenceRecorder(recording_dir, expert.check if task == "pipette" else None)
        if task == "vortex_mixer":
            expert.execute(3)
        else:
            expert.execute()

    terminal = None
    if lid_task:
        terminal = measure_lid(expert)
        tolerance_rad = 0.01
        # The mini MJCF has a latch but the upstream expert never engages it.
        requires_lock = task != "centrifuge_mini"
        criterion = "closed hinge within 0.01 rad" + (" with lock active" if requires_lock else "")
        success = (
            initial["lid_error_rad"] > tolerance_rad
            and terminal["lid_error_rad"] <= tolerance_rad
            and (terminal["lock_active"] or not requires_lock)
        )
    elif task == "thermal_mixer":
        control = expert.instrument.ui_state.main_parameter
        terminal = [control.time.seconds, control.set_temperature, control.frequency]
        target = list(expert.set_params)
        criterion = "exact target time, temperature and frequency"
        success = all(abs(a - b) < 1e-6 for a, b in zip(terminal, target))
        terminal = {"observed": [float(v) for v in terminal], "target": [float(v) for v in target]}
    elif task == "vortex_mixer":
        criterion = "upstream completion check is an unresolved placeholder"
        success = None
    else:
        criterion = "upstream task-specific completion check"
        success = bool(expert.check())
    return {
        "task": task, "seed": seed, "upstream_task": expert.task,
        "execution_completed": True, "success": success, "success_criterion": criterion,
        "initial_measurement": initial, "terminal_measurement": terminal,
        "sim_sec": float(expert.data.time), "wall_sec": perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autobio-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tasks", choices=EXPERTS, nargs="+", default=list(EXPERTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--probe", nargs=2, metavar=("TASK", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        task, seed = args.probe
        print(json.dumps(probe(args.autobio_dir, task, int(seed))))
        return
    if not args.out or args.timeout <= 0:
        parser.error("Pass an output path and a positive task timeout")
    if not args.autobio_dir.is_dir():
        parser.error("AutoBio directory does not exist")
    autobio_dir = args.autobio_dir.resolve()
    out_path = args.out.resolve()
    trials = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for task in dict.fromkeys(args.tasks):
        for seed in dict.fromkeys(args.seeds):
            cmd = [
                sys.executable, str(Path(__file__).resolve()), "--autobio-dir", str(autobio_dir),
                "--probe", task, str(seed),
            ]
            row = {"task": task, "seed": seed, "execution_completed": False, "success": None}
            try:
                result = subprocess.run(
                    cmd,
                    cwd=str(autobio_dir),
                    text=True,
                    capture_output=True,
                    timeout=args.timeout,
                    check=False,
                )
                if result.returncode == 0:
                    row = json.loads(result.stdout.strip().splitlines()[-1])
                else:
                    row["error"] = (result.stderr.strip() or result.stdout.strip())[-2000:]
            except subprocess.TimeoutExpired:
                row["error"] = f"Upstream reference exceeded {args.timeout:g} seconds"
            trials.append(row)
            print(json.dumps(row), flush=True)
            by_task: dict[str, dict[str, int]] = {}
            for item in trials:
                bucket = by_task.setdefault(item["task"], {"passed": 0, "total": 0, "unresolved": 0})
                bucket["total"] += 1
                bucket["passed"] += item["success"] is True
                bucket["unresolved"] += item["success"] is None
            summary = {
                "passed": sum(item["success"] is True for item in trials),
                "unresolved": sum(item["success"] is None for item in trials),
                "total": len(trials),
                "by_task": by_task,
            }
            data = {"controller": "upstream AutoBio expert", "summary": summary, "trials": trials}
            tmp = out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            tmp.replace(out_path)


if __name__ == "__main__":
    main()
