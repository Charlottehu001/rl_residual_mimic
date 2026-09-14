#!/usr/bin/env bash
# Live, inspectable WP1 demo. Run this in a VS Code integrated terminal.
set -euo pipefail

source /home/jiajia/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
cd "$(dirname "$0")/.."

# WebRTC uses port 49100 for signalling. In VS Code Remote-SSH, forward it in
# the Ports panel, then connect a local Isaac Sim WebRTC Streaming Client to
# localhost:49100. Keep this terminal open while watching the scene.
python -m franka_robotiq_env.isaac_ros2_control --livestream 2 --builtin-circle
