# Project working conventions

## Scientific scope correction — RGB-only zero-shot, 2026-09-16

The main pipeline must predict object geometry/pose, hand geometry/pose and contact from RGB. Dataset GT meshes, poses, boxes, masks, contact labels, camera world poses and known object dimensions are forbidden inference inputs, including their derived artifacts. Prior HOT3D annotation-based demonstrations are legacy geometry lessons, not RGB-only extraction or research contributions. See the mandatory protocol in `AGENTS.md`.

Use pretrained models without target-sequence training/fine-tuning; disclose prompts, possible pretraining overlap, camera/scale assumptions and per-sequence optimization. Keep RGB inputs isolated under `artifacts/rgb_only/` and perception code under `perception/`. No GT evaluation unless separately authorized. Never hide RGB ambiguity using known object size or a scanned mesh.

## Priority 1 — visual evidence and teaching at every small step

The user's highest-priority project workflow requirement is to learn through **immediately presented, stepwise visual results**, subject to system, safety and permission constraints. Read `AGENTS.md` for the persistent execution checklist and project memory.

- Explain the purpose, execute one small technical step, save and inspect a real PNG/MP4, **present it to the user immediately**, and explain what it establishes and what it does not before advancing.
- Saving files without showing them is not delivery. Logs, progress messages and an end-of-run video dump do not replace stepwise visual teaching.
- For grasping, separately show settling, above-object positioning, descent, closing, lifting, holding and release. Prefer execution checkpoints. Show failures and anomalies too.
- If visualization fails, prioritize fixing it and pause new technical stages. For administrative-only changes, show the actual diff/check rather than inventing a simulation image.
- This corrects the 2026-09-15 failure to present already-rendered stage images before continuing. Do not repeat it.

## Visualisation in an SSH / VS Code workflow

- **Standing rule — no remote interactive rendering:** this project is developed over SSH, so do not require an Isaac Sim/Isaac Lab viewport, livestream, WebRTC client, X11 forwarding, or any other remote-rendering session for normal validation.  Do not start one unless the user explicitly asks for it.
- This does not remove the visual-validation requirement.  When visual evidence is needed, render and save a local image, image sequence, or video artifact in the repository workspace so it can be opened from VS Code after the run finishes.
- Render stepwise: every meaningful pipeline stage must leave an inspectable visual result, not merely terminal output.  Use PNGs for state/trajectory/reward diagnostics and short MP4s for motion, contact, grasping, or policy behaviour.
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
