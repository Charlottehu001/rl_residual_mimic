# Project working conventions

## Visualisation in an SSH / VS Code workflow

- Do not rely on an interactive Isaac Sim or Isaac Lab viewport delivered over SSH.
- When visual evidence is needed, generate a local image, image sequence, or video artifact and place it in the project so it can be inspected from VS Code.
- Keep rendering artifacts reproducible: record the command, scene, camera, and timestamp that produced them.

## Learning-first progress reporting

- This project is also a learning workflow.  Treat an implementation milestone as incomplete until it has an inspectable artifact and a short beginner-oriented explanation.
- For every meaningful simulation or training change, save at least one local PNG, trajectory plot, or MP4 under `artifacts/` or the corresponding run log.  Prefer a short video when motion, contact, or policy behaviour is involved.
- Each report must state: what the artifact shows, which hypothesis it validates, and what it does **not** yet establish.  A one-iteration/random-policy video demonstrates the pipeline, for example; it is not evidence of a learned skill.
- When practical, pair the visual output with compact numeric evidence (reward curve, tracking error, success rate, or a table) and explain the relevant concept before introducing new terminology.

## Environment ownership

- Development for this project is performed from the `jiajia` account without `sudo`.
- Keep project Python dependencies, Isaac Sim, and Isaac Lab user-space packages inside `jiajia`'s Conda installation and environments.
- Do not store account credentials in this repository, scripts, documentation, shell history, or logs.
- The NVIDIA GPU driver remains a host-level dependency; it is intentionally not managed by Conda.
