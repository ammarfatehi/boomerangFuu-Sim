# syntax=docker/dockerfile:1

# --- Stage 1: Build Vite + Three.js viewer ---
FROM node:22-slim AS viewer-builder
WORKDIR /build/viewer
COPY viewer/package.json viewer/package-lock.json ./
RUN npm ci
COPY viewer/ ./
RUN npm run build

# --- Stage 2: Build Rust sim_core + Python bfu_sim wheel ---
FROM python:3.12-slim AS python-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH="/usr/local/cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY pyproject.toml ./
COPY sim_core/ ./sim_core/
COPY bfu_sim/ ./bfu_sim/
COPY data/ ./data/

RUN pip install --no-cache-dir maturin && \
    pip install --no-cache-dir . && \
    pip uninstall -y maturin

# --- Stage 3: Minimal runtime ---
FROM python:3.12-slim AS runtime
WORKDIR /app

COPY --from=python-builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH="/app" \
    PYTHONUNBUFFERED=1 \
    BFU_NATIVE_GAMEPAD=0 \
    HOST=0.0.0.0 \
    PORT=7860

COPY scripts/ ./scripts/
COPY tournament/ ./tournament/
COPY training/ ./training/
COPY data/ ./data/
COPY --from=viewer-builder /build/viewer/dist ./viewer/dist
RUN mkdir -p /app/replays

EXPOSE 7860
CMD ["python", "scripts/playtest_server.py"]
