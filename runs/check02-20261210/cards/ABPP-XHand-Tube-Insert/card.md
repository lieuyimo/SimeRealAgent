# ABPP-XHand-Tube-Insert 复现卡

- 状态：部分完成；采集回合成功，判定反例与视频尚待执行。
- 仓库提交：8e0ddd88c465fe3dbb01aa08e3f94b35e93d15d0（brief 提供；本次未重新读取 Git 元数据）。
- 场景：lab2.ply；任务目标：XHand 将试管插入目标位置。
- 命令：见 `commands.sh`，原命令为 `scripts/collect.py ABPP-XHand-Tube-Insert --num-envs 1 --no-balance-goals --num-episodes 1 --out-dir logs/smoke-ABPP-XHand-Tube-Insert`。
- seed：未显式设置，采集输出环境 seed=None。
- 结果：成功 1/1，失败 0/1，采集器显示 attempts=0；控制步数 357（成功回合输出），执行耗时约 141.49 秒（进度条）。
- zarr：`/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark/logs/smoke-ABPP-XHand-Tube-Insert/ABPP-XHand-Tube-Insert/replay_buffer.zarr`；统计目录占用 625614 bytes；成功 episode 1。
- 视频：待生成。
- 官方 success term 判定及构造反例：待执行；当前采集输出报告 success=True。
