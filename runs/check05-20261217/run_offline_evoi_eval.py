#!/usr/bin/env python3
"""P0-2 offline EVOI evaluation on Check 03 pilot36 + paired occlusion/divergence suite."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from webar_agent.evoi import (
    DEFAULT_LOSS,
    EVOIAgentPolicy,
    EntropyRelookPolicy,
    FixedRelookPolicy,
    NoRelookPolicy,
)
from webar_agent.gateway import ObservationGateway
from webar_agent.perception import (
    bayesian_update_belief,
    build_candidate_belief,
    calibrate_view_visibility_from_pilot,
    extract_rgb_visibility,
)
from webar_agent.scorer import score_episode_dispositions
from webar_agent.types import (
    Checkpoint,
    Disposition,
    Hypothesis,
    ObservationFeatures,
    UserOrder,
    ViewSpec,
)

PILOT_DIR = _REPO_ROOT / "runs" / "check03-20261211" / "pilot36"
SPLIT_CSV = _REPO_ROOT / "runs" / "check04-20261215" / "split.csv"
OUT_DIR = _REPO_ROOT / "runs" / "check05-20261217"


def _load_split_map(split_csv: Path) -> dict[int, str]:
    split_map: dict[int, str] = {}
    with split_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            split_map[int(row["parent_id"])] = row["split"].strip()
    return split_map


def _neighbor_rc(rc: tuple[int, int]) -> tuple[int, int]:
    r, c = rc
    return (r + 1 if r + 1 < 5 else r - 1, c)


def _run_gateway_checkpoint(
    gateway: ObservationGateway,
    policy: Any,
    checkpoint: Checkpoint,
    prior_hyps: tuple[Hypothesis, ...],
    view_specs: list[ViewSpec],
    p_vis_by_view: dict[str, float],
    gt_slot_by_view: dict[str, tuple[int, int] | None],
    rack_shift_by_view: dict[str, float | None],
) -> Any:
    decision = policy.decide(checkpoint, prior_hyps, view_specs, gateway.budget)
    gateway.log_decision_before_reveal(decision)
    if decision.should_relook and decision.chosen_view is not None:
        v_id = decision.chosen_view
        obs_relook = gateway.request_relook(v_id, decision)
        post_hyps = bayesian_update_belief(
            prior_hyps,
            obs_relook,
            p_vis=p_vis_by_view.get(v_id, 0.85),
            observed_slot_rc=gt_slot_by_view.get(v_id),
            rack_shift_est_mm=rack_shift_by_view.get(v_id),
        )
        # Recompute disposition using updated posterior without buying another view.
        final_dec = NoRelookPolicy(loss_cfg=policy.loss_cfg).decide(
            checkpoint, post_hyps, view_specs, gateway.budget
        )
        return decision.__class__(
            checkpoint=checkpoint,
            should_relook=True,
            chosen_view=v_id,
            r_now=final_dec.r_now,
            r_after_by_view=decision.r_after_by_view,
            c_move_by_view=decision.c_move_by_view,
            net_gain_by_view=decision.net_gain_by_view,
            divergent_actions=decision.divergent_actions,
            plausible_hypotheses=post_hyps,
            recommended_action=final_dec.recommended_action,
            reason=f"{decision.reason}->post({v_id})",
            policy_name=policy.policy_name,
        )
    return decision


def evaluate_pilot36(
    view_specs: list[ViewSpec],
    split_map: dict[int, str],
    log_path: Path,
) -> dict[str, Any]:
    """Run all 4 policies across the 36 real Check 03 pilot trials."""
    pilot_rows = list(csv.DictReader((PILOT_DIR / "pilot.csv").open("r", encoding="utf-8")))
    policies = [
        NoRelookPolicy(DEFAULT_LOSS),
        FixedRelookPolicy("back", DEFAULT_LOSS),
        EntropyRelookPolicy(0.45, DEFAULT_LOSS),
        EVOIAgentPolicy(DEFAULT_LOSS),
    ]

    p_vis_map = {v.view_id: v.p_vis for v in view_specs}
    results_by_policy: dict[str, list[dict[str, Any]]] = {p.policy_name: [] for p in policies}

    for row in pilot_rows:
        pid = int(row["pid"])
        split = split_map.get(pid, "unknown")
        r_str, c_str = row["hole"].split(",")
        target_rc = (int(r_str), int(c_str))
        order = UserOrder("centrifuge_10slot_2", target_rc[0], target_rc[1])
        ev = row["event"].strip()
        rack_shift = float(row["rack_shift_mm"])
        gt_actual_rc = _neighbor_rc(target_rc) if ev == "neighbor" else target_rc

        front_feat = extract_rgb_visibility(
            PILOT_DIR / "img" / Path(row["img_front"]).name, view_id="front"
        )
        back_feat = extract_rgb_visibility(
            PILOT_DIR / "img" / Path(row["img_back"]).name, view_id="back"
        )
        right_feat = extract_rgb_visibility(
            PILOT_DIR / "img" / Path(row["img_right"]).name, view_id="right"
        )

        for pol in policies:
            ep_id = f"pilot_p{pid:02d}_{ev}_{pol.policy_name}"
            gw = ObservationGateway(
                episode_id=ep_id,
                user_order=order,
                initial_obs=front_feat,
                hidden_views={"back": back_feat, "right": right_feat},
                budget=1,
                log_path=log_path,
            )
            obs0 = gw.observe_initial()

            # Pre-grasp checkpoint
            pre_shift = rack_shift if ev == "moved" else 0.0
            pre_hyps = build_candidate_belief(
                order, Checkpoint.PRE_GRASP, obs0, rack_shift_est_mm=pre_shift
            )
            pre_dec = _run_gateway_checkpoint(
                gw,
                pol,
                Checkpoint.PRE_GRASP,
                pre_hyps,
                view_specs,
                p_vis_map,
                {"back": target_rc, "right": None},
                {"back": pre_shift, "right": pre_shift},
            )

            # Post-release checkpoint
            post_slot = gt_actual_rc if not obs0.occluded else None
            post_hyps = build_candidate_belief(
                order,
                Checkpoint.POST_RELEASE,
                obs0,
                rack_shift_est_mm=rack_shift,
                detected_slot_rc=post_slot,
            )
            post_dec = _run_gateway_checkpoint(
                gw,
                pol,
                Checkpoint.POST_RELEASE,
                post_hyps,
                view_specs,
                p_vis_map,
                {
                    "back": gt_actual_rc if back_feat.tube_visible else None,
                    "right": gt_actual_rc if right_feat.tube_visible else None,
                },
                {"back": rack_shift, "right": rack_shift},
            )

            ep_score = score_episode_dispositions(
                pre_decision=pre_dec,
                post_decision=post_dec,
                gt_event=ev,
                gt_actual_rc=gt_actual_rc,
                target_rc=target_rc,
                relook_count=gw.relooks_used,
            )
            ep_score["pid"] = pid
            ep_score["split"] = split
            ep_score["back_occluded"] = back_feat.occluded
            results_by_policy[pol.policy_name].append(ep_score)

    return _aggregate_policy_metrics(results_by_policy, split_keys=("dev", "val", "test"))


def evaluate_stress_suite(
    view_specs: list[ViewSpec],
    log_path: Path,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Run 40-episode paired occlusion & divergence stress suite (4 regimes x 10 holes)."""
    rng = random.Random(seed)
    p_vis_back = next(v.p_vis for v in view_specs if v.view_id == "back")
    p_vis_map = {v.view_id: v.p_vis for v in view_specs}

    policies = [
        NoRelookPolicy(DEFAULT_LOSS),
        FixedRelookPolicy("back", DEFAULT_LOSS),
        EntropyRelookPolicy(0.45, DEFAULT_LOSS),
        EVOIAgentPolicy(DEFAULT_LOSS),
    ]
    holes = [(r, c) for r in range(5) for c in range(2)]
    regimes = (
        "clear_normal",
        "divergent_occluded",
        "non_divergent_ambiguous",
        "clear_neighbor",
    )
    results_by_policy: dict[str, list[dict[str, Any]]] = {p.policy_name: [] for p in policies}

    for regime in regimes:
        for h_idx, target_rc in enumerate(holes):
            order = UserOrder("centrifuge_10slot_2", target_rc[0], target_rc[1])
            nb_rc = _neighbor_rc(target_rc)

            if regime == "clear_normal":
                gt_event = "normal"
                gt_actual_rc = target_rc
                front_obs = ObservationFeatures("front", 0.11, 0.0017, True, True, False)
                back_obs = ObservationFeatures("back", 0.19, 0.0045, True, True, False)
                post_hyps_fn = lambda obs: build_candidate_belief(
                    order, Checkpoint.POST_RELEASE, obs, detected_slot_rc=target_rc
                )
            elif regime == "clear_neighbor":
                gt_event = "neighbor"
                gt_actual_rc = nb_rc
                front_obs = ObservationFeatures("front", 0.11, 0.0017, True, True, False)
                back_obs = ObservationFeatures("back", 0.19, 0.0045, True, True, False)
                post_hyps_fn = lambda obs: build_candidate_belief(
                    order, Checkpoint.POST_RELEASE, obs, detected_slot_rc=nb_rc
                )
            elif regime == "divergent_occluded":
                # Balanced 5 normal / 5 misplaced with front occlusion -> divergent dispositions.
                is_misplaced = (h_idx % 2 == 1)
                gt_event = "neighbor" if is_misplaced else "normal"
                gt_actual_rc = nb_rc if is_misplaced else target_rc
                front_obs = ObservationFeatures(
                    "front", 0.11, 0.0001, True, False, True, candidate_slots=(target_rc, nb_rc)
                )
                back_visible = rng.random() < p_vis_back
                back_obs = ObservationFeatures(
                    "back",
                    0.20,
                    0.0048 if back_visible else 0.0001,
                    True,
                    back_visible,
                    not back_visible,
                )
                post_hyps_fn = lambda obs: (
                    Hypothesis(
                        "occ_in_target",
                        "normal",
                        target_rc,
                        False,
                        0.50,
                        Disposition.ACCEPT_COMPLETE,
                        target_rc,
                    ),
                    Hypothesis(
                        "occ_neighbor",
                        "neighbor",
                        nb_rc,
                        False,
                        0.50,
                        Disposition.FLAG_MISPLACED,
                        target_rc,
                    ),
                )
            else:
                # Non-divergent ambiguity: two plausible misplaced neighbor slots -> same FLAG_MISPLACED.
                gt_event = "neighbor"
                alt_rc = (nb_rc[0], 1 - nb_rc[1])
                gt_actual_rc = nb_rc
                front_obs = ObservationFeatures(
                    "front", 0.11, 0.0012, True, True, False, candidate_slots=(nb_rc, alt_rc)
                )
                back_obs = ObservationFeatures("back", 0.19, 0.0045, True, True, False)
                post_hyps_fn = lambda obs: (
                    Hypothesis(
                        "ambig_nb_a",
                        "neighbor",
                        nb_rc,
                        False,
                        0.55,
                        Disposition.FLAG_MISPLACED,
                        target_rc,
                    ),
                    Hypothesis(
                        "ambig_nb_b",
                        "neighbor",
                        alt_rc,
                        False,
                        0.45,
                        Disposition.FLAG_MISPLACED,
                        target_rc,
                    ),
                )

            right_obs = ObservationFeatures("right", 0.045, 0.0, True, False, True)

            for pol in policies:
                ep_id = f"stress_{regime}_{h_idx:02d}_{pol.policy_name}"
                gw = ObservationGateway(
                    episode_id=ep_id,
                    user_order=order,
                    initial_obs=front_obs,
                    hidden_views={"back": back_obs, "right": right_obs},
                    budget=1,
                    log_path=log_path,
                )
                obs0 = gw.observe_initial()
                pre_hyps = build_candidate_belief(
                    order,
                    Checkpoint.PRE_GRASP,
                    ObservationFeatures("front", 0.11, 0.0017, True, True, False),
                    rack_shift_est_mm=0.0,
                )
                pre_dec = _run_gateway_checkpoint(
                    gw,
                    pol,
                    Checkpoint.PRE_GRASP,
                    pre_hyps,
                    view_specs,
                    p_vis_map,
                    {"back": target_rc, "right": None},
                    {"back": 0.0, "right": 0.0},
                )
                post_hyps = post_hyps_fn(obs0)
                post_dec = _run_gateway_checkpoint(
                    gw,
                    pol,
                    Checkpoint.POST_RELEASE,
                    post_hyps,
                    view_specs,
                    p_vis_map,
                    {"back": gt_actual_rc if back_obs.tube_visible else None, "right": None},
                    {"back": 0.0, "right": 0.0},
                )
                ep_score = score_episode_dispositions(
                    pre_decision=pre_dec,
                    post_decision=post_dec,
                    gt_event=gt_event,
                    gt_actual_rc=gt_actual_rc,
                    target_rc=target_rc,
                    relook_count=gw.relooks_used,
                )
                ep_score["regime"] = regime
                results_by_policy[pol.policy_name].append(ep_score)

    return _aggregate_policy_metrics(results_by_policy, split_keys=regimes, group_col="regime")


def _aggregate_policy_metrics(
    results_by_policy: dict[str, list[dict[str, Any]]],
    split_keys: tuple[str, ...],
    group_col: str = "split",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pol_name, rows in results_by_policy.items():
        n = len(rows)
        acc = sum(r["both_first_dispositions_correct"] for r in rows) / max(1, n)
        fa = sum(r["false_accept"] for r in rows) / max(1, n)
        fal = sum(r["false_alarm"] for r in rows) / max(1, n)
        relook_rate = sum(r["relook_count"] for r in rows) / max(1, n)
        by_group = {}
        for gk in split_keys:
            sub = [r for r in rows if r.get(group_col) == gk]
            if not sub:
                continue
            by_group[gk] = {
                "n": len(sub),
                "first_disp_acc": round(
                    sum(r["both_first_dispositions_correct"] for r in sub) / len(sub), 4
                ),
                "false_accept_rate": round(
                    sum(r["false_accept"] for r in sub) / len(sub), 4
                ),
                "relook_rate": round(
                    sum(r["relook_count"] for r in sub) / len(sub), 4
                ),
            }
        out[pol_name] = {
            "n": n,
            "first_disp_acc": round(acc, 4),
            "false_accept_rate": round(fa, 4),
            "false_alarm_rate": round(fal, 4),
            "relook_rate": round(relook_rate, 4),
            "total_relooks": int(sum(r["relook_count"] for r in rows)),
            "by_group": by_group,
        }
    return out


def _write_report(
    out_path: Path,
    vis_cal: dict[str, dict[str, float]],
    view_specs: list[ViewSpec],
    pilot_summary: dict[str, Any],
    stress_summary: dict[str, Any],
    closed_loop_path: Path,
) -> None:
    lines = [
        "# Check 05 P0 进度与离线 EVOI 评估报告（2026-12-08）",
        "",
        "## 一、Dev 集可见概率标定（严格仅用 `split=dev`, p00–p05）",
        "",
        "| 视角 | dev 样本数 | `P_vis`（架+管同时可见） | `P(tube_vis)` | `P(occluded)` | `C_move`（冻结） | 可达 |",
        "|---|---|---|---|---|---|---|",
    ]
    for spec in view_specs:
        c = vis_cal[spec.view_id]
        lines.append(
            f"| `{spec.view_id}` | {int(c['n_dev'])} | {c['p_vis']:.4f} | {c['p_tube_vis']:.4f} | "
            f"{c['p_occluded']:.4f} | {spec.c_move:.2f} | {'✅' if spec.reachable else '❌'} |"
        )

    lines += [
        "",
        "## 二、Check 03 真实 `pilot36`（36 条实渲染图像）四策略对比",
        "",
        "| 策略 | 首次处置准确率 | 误放行率 | 误报率 | 补看率 (次数/36) |",
        "|---|---|---|---|---|",
    ]
    for pname, m in pilot_summary.items():
        lines.append(
            f"| `{pname}` | {m['first_disp_acc']*100:.1f}% | {m['false_accept_rate']*100:.1f}% | "
            f"{m['false_alarm_rate']*100:.1f}% | {m['relook_rate']*100:.1f}% ({m['total_relooks']}/{m['n']}) |"
        )

    lines += [
        "",
        "## 三、配对遮挡与分歧压力测试（4 种情景 × 10 孔 = 40 条）",
        "",
        "| 策略 | 总准确率 | 总误放行 | 总补看率 | `divergent_occluded` 准确率/补看 | `non_divergent_ambiguous` 准确率/补看 |",
        "|---|---|---|---|---|---|",
    ]
    for pname, m in stress_summary.items():
        div = m["by_group"]["divergent_occluded"]
        nondiv = m["by_group"]["non_divergent_ambiguous"]
        lines.append(
            f"| `{pname}` | {m['first_disp_acc']*100:.1f}% | {m['false_accept_rate']*100:.1f}% | "
            f"{m['relook_rate']*100:.1f}% ({m['total_relooks']}/{m['n']}) | "
            f"{div['first_disp_acc']*100:.1f}% / {div['relook_rate']*100:.0f}% | "
            f"{nondiv['first_disp_acc']*100:.1f}% / {nondiv['relook_rate']*100:.0f}% |"
        )

    lines += [
        "",
        "## 四、V100 闭环运行记录与命令",
        "",
    ]
    if closed_loop_path.exists():
        cl = json.loads(closed_loop_path.read_text(encoding="utf-8"))
        lines.append(f"已同步 V100 闭环结果：`{closed_loop_path.name}`（relook_source=`{cl.get('relook_source')}`）。\n")
        lines.append("| Mode | Target | Actual | Derived XY Err (mm) | Z (mm) | Legacy Pass | Derived Pass |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in cl.get("results", []):
            act = f"R{r['actual_hole_rc'][0]+1}C{r['actual_hole_rc'][1]+1}"
            lines.append(
                f"| `{r['mode']}` | `{r['target_hole_label']}` | `{act}` | {r['xy_err_derived_mm']:.2f} | "
                f"{r['z_mm']:.2f} | {r['legacy_cached_success']} | **{r['derived_truth_success']}** |"
            )
    else:
        lines += [
            "若在 V100 补跑/重跑闭环与遮挡渲染，可执行：",
            "```bash",
            "rsync -az -e 'ssh -F /tmp/v100.sshcfg' /home/yimo/Proj/My/VR-webAR/src /home/yimo/Proj/My/VR-webAR/runs/check05-20261217/run_closed_loop_abc.py /home/yimo/Proj/My/VR-webAR/runs/check05-20261217/export_scene_v4_occluded.py v100:/tmp/p0_run/",
            "v100x \"source ~/.local/share/vr-webar/env.sh >/dev/null 2>&1; export PATH=\\$(dirname \\$WEBAR_DEXBIO_PYTHON):\\$PATH; cd /home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark; export PYTHONPATH=\\$PWD:/tmp/p0_run/src MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=1; \\$WEBAR_DEXBIO_PYTHON /tmp/p0_run/run_closed_loop_abc.py --out /home/user/tmpwork/check05/closed_loop_abc.json\"",
            "```",
        ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "causal_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    split_map = _load_split_map(SPLIT_CSV)
    vis_cal = calibrate_view_visibility_from_pilot(
        PILOT_DIR / "pilot.csv", SPLIT_CSV, PILOT_DIR / "img", dev_split_name="dev"
    )
    view_specs = [
        ViewSpec("back", p_vis=vis_cal["back"]["p_vis"], c_move=0.08, reachable=True),
        ViewSpec("right", p_vis=vis_cal["right"]["p_vis"], c_move=0.12, reachable=False),
    ]

    pilot_summary = evaluate_pilot36(view_specs, split_map, log_path)
    stress_summary = evaluate_stress_suite(view_specs, log_path)

    summary = {
        "loss_cfg": DEFAULT_LOSS,
        "dev_visibility_calibration": vis_cal,
        "view_specs": [
            {"view_id": v.view_id, "p_vis": round(v.p_vis, 4), "c_move": v.c_move, "reachable": v.reachable}
            for v in view_specs
        ],
        "pilot36": pilot_summary,
        "stress_suite": stress_summary,
    }
    (OUT_DIR / "offline_evoi_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report(
        OUT_DIR / "REPORT-P0.md",
        vis_cal,
        view_specs,
        pilot_summary,
        stress_summary,
        OUT_DIR / "closed_loop_abc.json",
    )
    print(f"Wrote {OUT_DIR / 'offline_evoi_summary.json'}")
    print(f"Wrote {log_path}")
    print(f"Wrote {OUT_DIR / 'REPORT-P0.md'}")
    print("PILOT36 EVOI:", pilot_summary["evoi_agent"])
    print("STRESS EVOI:", stress_summary["evoi_agent"])
    print("STRESS ENTROPY:", stress_summary["entropy_relook"])


if __name__ == "__main__":
    main()
