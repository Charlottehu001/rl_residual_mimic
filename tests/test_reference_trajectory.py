import numpy as np
import pytest

from rl.reference_trajectory import ReferenceTrajectory
from rl.make_lift_reference import build_reference
from rl.tracking_reward import gaussian_tracking_reward


def make_trajectory() -> ReferenceTrajectory:
    count = 3
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (count, 1))
    return ReferenceTrajectory(
        time_s=np.array([0.0, 0.02, 0.04]),
        tcp_pos_m=np.zeros((count, 3)),
        tcp_quat_wxyz=quat,
        gripper_width_m=np.array([0.085, 0.04, 0.0]),
        object_pos_m=np.zeros((count, 3)),
        object_quat_wxyz=quat,
        phase=np.array([0, 1, 2]),
    )


def test_round_trip_and_nearest_sample(tmp_path):
    trajectory = make_trajectory()
    path = tmp_path / "reference.npz"
    trajectory.save(path)
    loaded = ReferenceTrajectory.load(path)
    assert loaded.sample_index(-1.0) == 0
    assert loaded.sample_index(0.021) == 2
    assert loaded.phase.tolist() == [0, 1, 2]


def test_rejects_non_unit_quaternion():
    trajectory = make_trajectory()
    with pytest.raises(ValueError, match="unit quaternions"):
        ReferenceTrajectory(
            time_s=trajectory.time_s,
            tcp_pos_m=trajectory.tcp_pos_m,
            tcp_quat_wxyz=np.zeros((3, 4)),
            gripper_width_m=trajectory.gripper_width_m,
            object_pos_m=trajectory.object_pos_m,
            object_quat_wxyz=trajectory.object_quat_wxyz,
            phase=trajectory.phase,
        )


def test_synthetic_lift_reference_has_four_phases():
    reference = build_reference()
    assert reference.phase.tolist()[0] == 0
    assert set(reference.phase.tolist()) == {0, 1, 2, 3}
    assert reference.object_pos_m[-1, 2] == pytest.approx(0.205)


def test_tracking_reward_has_physical_interpretation():
    reward = gaussian_tracking_reward(np.array([0.0, 0.02, 0.04]), scale_m=0.02)
    assert reward[0] == pytest.approx(1.0)
    assert reward[1] == pytest.approx(np.exp(-1.0))
    assert reward[2] < reward[1]
