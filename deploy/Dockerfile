FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa \
    PUBLIC_DEMO=1 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pure-NumPy RL policy (rl_wiper_policy.npz) removes any runtime PyTorch dependency.
RUN pip install --no-cache-dir \
    "mujoco==4.0.1" \
    "mujoco-studio==4.0.1" \
    "mujoco-studio-wasm==4.0.1" \
    numpy \
    scipy \
    pillow \
    opencv-python-headless

COPY . /app

EXPOSE 8080

CMD ["python", "server.py", "--port", "8080", "--public"]
