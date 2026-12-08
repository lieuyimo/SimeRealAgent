# 插入动作由谁负责：脚本策略探查

- 日期：2026-12-08
- 问题：没有训练好的策略模型，谁来执行插入？
- 结论：**不需要学习模型。环境自带 scripted policy，能跑完整 11 阶段。**

## 一、策略在哪

`src/policies/xhand_tube_insert.py`（V100 上类名 `AbppXHandTubeInsertPolicy`，
本地 `upstream/DexBioLab` 是旧版 `XHandTubeInsertPolicy` —— **两边不是同一版本**）。

`scripts/collect.py` 文件头即写明：**"Collect scripted-policy demonstrations"**。
入口 `src.policies.make_scene_policy(task_id, action_shape, device, env, ...)`。

检查 02 里 `collect.py --num-envs 1` 的 `success=True` 就是它跑出来的。

## 二、11 阶段状态机

```
APPROACH → ALIGN → GRASP → LIFT → MOVE → PRE_INSERT
         → INSERT → INSERT_HOLD → RELEASE → DONE → HOLD
```

实测（`verify_a.py`，760 步上限）：

| 步数 | stage | 管子 z | 说明 |
|---|---|---|---|
| 100 | 0 APPROACH | 5.5 mm | 接近 |
| 200 | 3 LIFT | 31.8 mm | **已夹起** |
| 300 | 4 MOVE | 107.9 mm | 搬运 |
| 400 | 6 INSERT | 44.3 mm | 下放 |
| 500 | 9 DONE | 5.5 mm | 放下 |
| 700 | 10 HOLD | 5.5 mm | 抬臂退开 |

每阶段轨迹 41 步，完整 episode 约 **450+ 步**（420 步不够，这是第一次失败的原因）。

## 三、关键机制：策略读的是缓存目标

`_plan_move()` 里：

```python
elif "target_tube_pose_w" in obs:
    target_tube_pose = obs["target_tube_pose_w"][idxs].clone()
```

而 `target_tube_pose_w` 是 **reset 时缓存的**（`reset_xhand_tube_insert_tube_and_target`）。

**所以：架子在缓存之后移动，策略仍会插到旧位置。**
这正是我们研究的"不补看"的物理机制，而且官方脚本策略自己就实现了它。

## 四、尚未打通的环节（诚实记录）

手动驱动时落点偏 70 mm（≈2 个孔距，72 mm），三次都 WRONG。
策略跑完了全部阶段、管子确实被夹起并放下，但没进目标孔。

**未定位原因**，已排除的：
- action 维度对（单动作空间 19 = 7 palm + 12 XHand，nu=18 是 MuJoCo 驱动数）
- obs 全部齐（`pinch_site_pose_w` / `tube_body_pose_w` / `target_tube_pose_w` / `slot1_site_pose_w`）
- 无 `mode="interval"` 事件，架子不会在 episode 中移动
- `target` 与当前架位一致（误差 2e-5 mm）

**最可能**：我重写了驱动循环，而 `collect.py` 的循环有额外处理：

```python
obs, _ = env.reset()
reset_fn = getattr(policy, "reset", None)
if reset_fn is not None:
    reset_fn()                     # ← 我没调 policy.reset()
while ...:
    action = policy(obs)           # ← 用 step 返回的 obs，不是 om.compute()
    next_obs, reward, done, extras = env.step(action)
    obs = next_obs
```

**下一步应直接复用 `collect.py` 的驱动，而不是自己写循环。**

## 五、另一个坑

`env.reset()` 之后立即读 mocap 会拿到 **reset 前**的值。
`randomize_target_rack_xy` 每次 reset 随机偏 10–20 mm，
所以"没移架却观察到 rackShift=+10mm"是记录时机问题，不是架子真的漂移。

必须在 `env.reset()` 之后再 `step` 一次，或从 `env.sim.data` 重新读。

## 六、对研究设计的价值

脚本策略不是障碍，**它是实验装置的一部分**：

```
用户点孔 → reset 缓存 target
  → 脚本策略执行 11 阶段插入
  → 中途架子被移动（mocap）
  → 策略仍读旧 target → 插到旧位置   ← "不补看"的后果
  → 若补看并更新 target → 插到新位置 ← "补看"的收益
```

**这条链路不需要任何学习模型，全部可离线复现。**

## 七、根因定位与修复（2026-12-08）

上述「落点偏 70 mm、三次全 WRONG、且 A 组自己动了 +10 mm」的三个现象已经定位清楚：

1. **内置 `terminations["success"]` 触发了自动 `reset()`**：`ABPP-XHand-Tube-Insert` 配置在 `env_cfgs.py:806` 注册了 `"success": TerminationTermCfg(func=check_success, ...)`。原脚本 `verify_a.py` / `check_insert.py` 忽略了 `env.step()` 返回的 `done/terminated`，导致管子刚插入成功（约第 360–460 步）就被 `ManagerBasedRlEnv.step()` **立即自动重置**——管子瞬间被传回 1 号架（距目标孔 70–180 mm），`randomize_target_rack_xy` 也被重新执行（这就是 A 组未移架却出现 `rackShift=+10.0mm` 的原因）。
2. **`check_insert.py` 补看分支误改 `qpos`**：原脚本第 55 行在 `relook=True` 时把 `env.sim.data.qpos[0,18:21]` 一起覆盖成了 `newp`，等价于直接瞬移试管而非只更新目标缓存。
3. **官方 `check_success` 对 B 组（移架不补看）会假通过**：官方 `check_success` 读取缓存的 `abpp_xhand_tube_insert_target_tube_pose_w`，因此移架后管子插到原空处反而会被官方项判 `True`。

**修复已落地**：见 [`runs/check05-20261217/run_closed_loop_abc.py`](../check05-20261217/run_closed_loop_abc.py)——移除 `cfg.terminations["success"]` 防止中途自重置、沿用 `collect.py` 的 `RslRlVecEnvWrapper + policy.reset() + obs=next_obs` 驱动、补看时只更新 `target_tube_pose_w` 绝不改 `qpos`，并使用 `src/webar_agent/scorer.py` 的派生真值评分器（由当前架姿与原始 `(row, col)` 重算真值孔心）。
