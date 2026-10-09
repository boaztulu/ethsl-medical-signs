#!/bin/bash -l
# Rebuilds the two project environments from scratch:
#   ethsl     training, evaluation, RTMW whole-body pose (onnxruntime on CPU)
#   ethsl-mp  MediaPipe legacy Holistic landmarks
# Usage: bash -l env/create_envs.sh   (needs Linux, conda with mamba, and internet access)
# The requirements-*.lock.txt files record the versions the reported experiments ran with
# (pip list --format=freeze); they are a reference and are not rewritten by this script.
set -eo pipefail
# Packages in ~/.local must not leak into these environments (pip would treat them as
# already installed, and jobs would import them): every project job sets the same flag.
export PYTHONNOUSERSITE=1
command -v module > /dev/null && module load conda   # clusters with environment modules
ENVS="${ETHSL_ENVS:-$HOME/.conda/envs}"   # set ETHSL_ENVS (see slurm/site.example.sh) to build elsewhere
HERE=$(cd "$(dirname "$0")" && pwd)

if [ ! -x "$ENVS/ethsl/bin/python" ]; then mamba create -y -q -p "$ENVS/ethsl" python=3.11 pip; fi
"$ENVS/ethsl/bin/pip" install -q --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
"$ENVS/ethsl/bin/pip" install -q --no-cache-dir -r "$HERE/requirements-ethsl.txt"
"$ENVS/ethsl/bin/pip" install -q --no-cache-dir --no-deps rtmlib

if [ ! -x "$ENVS/ethsl-mp/bin/python" ]; then mamba create -y -q -p "$ENVS/ethsl-mp" python=3.11 pip; fi
"$ENVS/ethsl-mp/bin/pip" install -q --no-cache-dir -r "$HERE/requirements-mp.txt"

"$ENVS/ethsl/bin/python" -c "import torch, torchvision, cv2, av, onnxruntime, rtmlib, timm, transformers, sklearn, pandas; print('ethsl OK | torch', torch.__version__, '| cuda build', torch.version.cuda, '| onnxruntime', onnxruntime.__version__)"
"$ENVS/ethsl-mp/bin/python" -c "import mediapipe as mp, numpy, cv2; print('ethsl-mp OK | mediapipe', mp.__version__, '| legacy solutions:', hasattr(mp, 'solutions'), '| numpy', numpy.__version__)"
