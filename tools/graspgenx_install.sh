#!/bin/bash
# Project-local env for GraspGenX (NVlabs/GraspGenX, Apache-2.0 code; NVIDIA Open Model License weights).
# The Isaac env is untouched. User approved the install on 2026-10-31.
set -e
export PIP_CONFIG_FILE=/dev/null   # the user pip.conf adds an unreachable NGC extra index
cd /home/jiajia/repos/rl_residual_mimic/tools
[ -x ./graspgenx_env/bin/python ] || /home/jiajia/miniconda3/bin/conda create -y -p ./graspgenx_env --override-channels -c conda-forge python=3.10 >/dev/null
E=./graspgenx_env/bin
$E/pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
(cd GraspGenX && ../graspgenx_env/bin/pip install -q -e .)
$E/python -c "import torch, graspgenx; print('torch', torch.__version__, torch.cuda.is_available()); from graspgenx import get_gripper_descriptions_root; print(get_gripper_descriptions_root())"
echo INSTALL_DONE
