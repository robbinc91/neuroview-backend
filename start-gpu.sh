#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
if [ -f .env ]; then
  HOST_PORT="$(grep -E '^HOST_PORT=' .env | cut -d= -f2- | tr -d '\r' | tail -n 1 || true)"
fi
HOST_PORT="${HOST_PORT:-8001}"
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
echo "GPU API http://0.0.0.0:${HOST_PORT}"
echo "Admin   http://0.0.0.0:${HOST_PORT}/admin"
