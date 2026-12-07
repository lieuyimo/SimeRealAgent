#!/usr/bin/env bash
source ~/.local/share/vr-webar/env.sh
export PATH=$(dirname $WEBAR_DEXBIO_PYTHON):$PATH
cd /home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
$WEBAR_DEXBIO_PYTHON scripts/collect.py ABPP-XHand-Tube-Insert --num-envs 1 --no-balance-goals --num-episodes 1 --out-dir logs/smoke-ABPP-XHand-Tube-Insert
