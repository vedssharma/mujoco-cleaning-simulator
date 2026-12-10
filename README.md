# MuJoCo Kitchen Cleaning Simulator

Autonomous Franka Emika Panda kitchen-cleanup simulation built with **MuJoCo 4** and **MuJoCo Studio WebViewer**.

> **Live Demo:** View and interact with this simulation live in your browser at **[https://mujoco-kitchen-cleanup.fly.dev](https://mujoco-kitchen-cleanup.fly.dev)** (switch camera angles, inject messes, toggle RL vs. scripted wiping, and watch live telemetry — allow a few seconds to wake up if the server was idle).

The robot autonomously sorts trash into an articulated hinged-lid bin (opening and closing the lid via physical contact), transfers dishes into the sink, organizes pantry items onto the shelf/counter, and picks up a kitchen sponge to sweep spilled crumbs.

## Key Capabilities

- **PPO RL Crumb-Wiping Policy** (`rl_wiper.py`, `checkpoints/rl_wiper_policy.npz`):
  - Trained for 32 PPO updates (163,840 env steps) and exported to pure NumPy for lightweight zero-PyTorch runtime inference.
  - Evaluated across 20 held-out seeds: **95.0% clearance** vs. **85.0%** for the 4-lane scripted wiper (`checkpoints/rl_wiper_metrics.json`).
- **Recursive Self-Improvement (RSI) & CRN Gauntlet** (`gauntlet.py`, `rsi_loop.py`, `checkpoints/champion_params.json`):
  - T0–T3 perturbation suite with Paired Common Random Numbers (CRN) and physical safety grading.
  - Held-out `VAL_SUITE` improved from **0.857** (`12.5%` full-clean SR) to **0.947** (`75.0%` SR, `W/L/T = 7/1/0`, `p = 0.035`).
  - With the articulated hinged bin lid and slip recovery enabled, `VAL_SUITE` achieves **0.911** mean score with zero safety vetoes across all 8 scenarios.
- **Pure-RGB Vision Perception** (`vision_perception.py`):
  - Overhead (`top_down`) and wrist (`panda_wrist_camera`) RGB object & crumb localization (**5.1 mm** mean error, **100.0%** cleanup with post-wipe `WIPE_VERIFY_SCAN` second-pass check).
- **Slip-Reactive Manipulation** (`robot_controller.py`):
  - Finger-closure proprioceptive slip detection during `TRANSIT` triggers automatic grasp retries.
- **Interactive MuJoCo Studio HUD** (`sim_plugin.py`, `viewer_plugin.py`, `messages.py`):
  - One-click **Demo Presets** (`Quick Demo`, `Full Mess + RL`, `Vision-Only RGB`, `Scripted vs RL`).
  - **Camera View** presets (`Free Orbit`, `Kitchen Overview`, `Overhead RGB`, `Sink Close-Up`, `Wrist Camera`) and live **Camera PiP** preview.
  - **Interactive Sandbox** buttons (`Nudge Item`, `Spill Crumbs`, `Re-Mess Item`) to test closed-loop recovery mid-episode.
  - Live **ImPlot** telemetry (`Contact (N)`, `EE Err (mm)`), benchmark summary table, and `PUBLIC_DEMO=1` UI gating.

## Project Structure

- `kitchen_scene.py` — Procedural `MjSpec` kitchen generator (walls, window, shelf, sink, cutting board, hinged trash bin, manipulable props, and seeded mess placement).
- `robot_controller.py` — Pick-place-lid-wipe state machine, damped-least-squares IK, slip recovery, and RL/scripted wiping dispatch.
- `rl_wiper.py` — PPO environment, trainer, and `NumpyWiperPolicy` runtime inference.
- `vision_perception.py` — Pure-RGB overhead & wrist object/crumb localizer.
- `gauntlet.py` & `rsi_loop.py` — Multi-tier CRN evaluation gauntlet and iterative parameter improvement loop.
- `messages.py`, `sim_plugin.py`, `viewer_plugin.py` — Decoupled MuJoCo Studio simulation & ImGui/ImPlot viewer plugins.
- `server.py` — Standalone MuJoCo Studio WebViewer entrypoint (`--port`, `--public`, `--seed`, `--mess`, `--check`).
- `deploy/` & `fly.toml` — Docker (`MUJOCO_GL=osmesa`), Caddy COOP/COEP reverse proxy, and Fly.io deployment configuration.
- `checkpoints/` — Pretrained PPO wiper weights (`rl_wiper_policy.npz`, `rl_wiper_ppo.pt`), RSI champion parameters, and evaluation metrics.
- `assets/franka_emika_panda/` — Franka Emika Panda MuJoCo Menagerie model.

## Quickstart

Install dependencies (Python 3.12+ recommended):

```bash
pip install "mujoco==4.0.1" "mujoco-studio==4.0.1" "mujoco-studio-wasm==4.0.1" numpy scipy pillow opencv-python-headless
```

Run the headless smoke check and start the web viewer:

```bash
python server.py --check
python server.py --port 8080
```

Then open `http://127.0.0.1:8080` in Chrome, Edge, or Firefox.

For public demo mode (hides local workspace paths and scene baking controls):

```bash
python server.py --port 8080 --public
```

## Docker & Cloud Deployment

See [deploy/README.md](deploy/README.md) for Docker, Caddy (COOP/COEP headers for `SharedArrayBuffer`), and Fly.io (`fly.toml`) instructions:

```bash
docker build -f deploy/Dockerfile -t kitchen-cleanup-demo .
docker run --rm -p 8080:8080 -e PUBLIC_DEMO=1 kitchen-cleanup-demo
```

## Attribution

- Robot model assets in `assets/franka_emika_panda/` are from MuJoCo Menagerie ([LICENSE](assets/franka_emika_panda/LICENSE)).
