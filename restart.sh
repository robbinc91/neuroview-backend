#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
if [ -f .env ]; then
  HOST_PORT="$(grep -E '^HOST_PORT=' .env | cut -d= -f2- | tr -d '\r' | tail -n 1 || true)"
fi
HOST_PORT="${HOST_PORT:-8001}"
docker compose restart
echo "Restarted. Health: http://127.0.0.1:${HOST_PORT}/health"
echo "Admin:   http://0.0.0.0:${HOST_PORT}/admin"
