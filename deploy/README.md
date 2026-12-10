# Hosting Panda Kitchen Cleanup Online

This directory packages the MuJoCo Studio WebViewer simulation (`kitchen_cleanup_sim`) for public or containerized hosting.

## Quick Local Check & Run

```bash
python server.py --check
python server.py --port 8080 --public
```

- `--public` sets `PUBLIC_DEMO=1`, hiding local filesystem workspace paths and the `Bake to scene.xml` button.
- Open `http://127.0.0.1:8080` in Chrome/Edge/Firefox.

## Docker Build & Run

From the repository root:

```bash
docker build -f deploy/Dockerfile -t kitchen-cleanup-demo .
docker run --rm -p 8080:8080 -e PUBLIC_DEMO=1 kitchen-cleanup-demo
```

Notes:
- Runtime RL wiping uses `checkpoints/rl_wiper_policy.npz` via pure NumPy, so PyTorch is **not** required inside the container image.
- `MUJOCO_GL=osmesa` enables CPU offscreen rendering inside Linux containers for `Vision-Only (RGB)` perception and live `Camera PiP` frames.

## HTTPS Reverse Proxy (COOP / COEP Required)

MuJoCo Studio WebAssembly uses `SharedArrayBuffer`, which browsers require to be served over HTTPS (or `localhost`) with cross-origin isolation headers:

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp`

Run Caddy alongside the container or app server:

```bash
DEMO_HOST=kitchen.example.com UPSTREAM=127.0.0.1:8080 caddy run --config deploy/Caddyfile
```

Caddy automatically handles Let's Encrypt TLS certificates and WebSocket proxying (`/ui`, `/state`).

## Cloud Hosting & Sizing Notes

- **Fly.io / Cloud Run / DigitalOcean / Hetzner VPS**:
  - Allocate at least **1 vCPU, 1 GB RAM** per container instance (`2 vCPU, 2 GB RAM` recommended if `Vision-Only (RGB)` or `Camera PiP` is enabled continuously).
  - Bind port `8080` (`PORT=8080`).
  - **Shared state note**: Each `server.py` container runs one stateful MuJoCo physics world; all connected browser tabs share the same simulation. For multi-user isolation in production, use per-session routing or scale horizontally with sticky routing.
  - On managed platforms that inject their own edge proxy (e.g. Cloud Run), either serve through `Caddyfile` inside the VM/pod or configure your CDN/load-balancer to emit the `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers above.
