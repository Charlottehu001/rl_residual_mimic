#!/usr/bin/env bash
# Record the already-validated external ROS2 -> TCP -> Isaac Lab control path.
# The output is a local MP4; no livestream, viewport, or WebRTC client is used.
set -eo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${project_dir}/artifacts/wp1_ros2_tcp_demo"
video_path="${output_dir}/external_ros2_tcp_circle.mp4"
mkdir -p "${output_dir}"

cleanup() {
  for task_pid in "${demo_pid:-}" "${bridge_pid:-}"; do
    if [[ -n "${task_pid}" ]] && kill -0 "${task_pid}" 2>/dev/null; then
      kill -INT "${task_pid}" 2>/dev/null || true
      wait "${task_pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

source /opt/ros/rolling/setup.bash
set -u
cd "${project_dir}"
/usr/bin/python3 -u -m franka_robotiq_env.ros2_bridge_node >"${output_dir}/bridge.log" 2>&1 &
bridge_pid=$!
/usr/bin/python3 -u -m franka_robotiq_env.ros2_circle_demo >"${output_dir}/circle_demo.log" 2>&1 &
demo_pid=$!

source /home/jiajia/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
python -u -m franka_robotiq_env.isaac_ros2_control \
  --headless \
  --enable_cameras \
  --record-video "${video_path}" \
  --record-fps 20 \
  --record-frames 240 \
  >"${output_dir}/isaac.log" 2>&1

if [[ ! -s "${video_path}" ]]; then
  echo "Recording failed: no non-empty video was written to ${video_path}" >&2
  exit 1
fi

echo "Saved: ${video_path}"
