"""Register the project task, then delegate to Isaac Lab's maintained PPO runner."""

from rl.isaac.tasks import TASK_ID

if __name__ == "__main__":
    import runpy
    import sys
    from pathlib import Path

    if "--task" not in sys.argv:
        sys.argv.extend(["--task", TASK_ID])
    runner = Path("/home/jiajia/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py")
    # The maintained runner imports its sibling ``cli_args.py`` by module name.
    sys.path.insert(0, str(runner.parent))
    runpy.run_path(str(runner), run_name="__main__")
