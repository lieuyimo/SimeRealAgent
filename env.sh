export WEBAR_ROOT="$HOME/Proj/VR-webAR"
export WEBAR_HOME="$HOME/.local/share/vr-webar"
export WEBAR_AUTO_BIO="$WEBAR_HOME/upstream/AutoBio/autobio"
export WEBAR_DEXBIO_ROOT="$WEBAR_HOME/upstream/DexBioLab"
export WEBAR_RUNS_DIR="$WEBAR_HOME/runs"
case ":${PYTHONPATH:-}:" in
  *":$WEBAR_ROOT/src:"*) ;;
  *) export PYTHONPATH="$WEBAR_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
export WEBAR_CPU_PYTHON="$WEBAR_HOME/cpu/bin/python"
export WEBAR_WARP_PYTHON="$WEBAR_HOME/warp/bin/python"
export WEBAR_ROBOSUITE_PYTHON="$WEBAR_HOME/robosuite/bin/python"
export WEBAR_DEXBIO_PYTHON="$WEBAR_HOME/dexbiolab/bin/python"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export CUDA_HOME=/usr/local/cuda-12.9
case ":$PATH:" in
  *":$CUDA_HOME/bin:"*) ;;
  *) export PATH="$CUDA_HOME/bin:$PATH" ;;
esac
case ":${LD_LIBRARY_PATH:-}:" in
  *":$CUDA_HOME/lib64:"*) ;;
  *) export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
