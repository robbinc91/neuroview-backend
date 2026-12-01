#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
if [ -f .env ]; then
  HOST_PORT="$(grep -E '^HOST_PORT=' .env | cut -d= -f2- | tr -d '\r' | tail -n 1 || true)"
fi
HOST_PORT="${HOST_PORT:-8001}"
docker compose ps
echo
echo "GET http://127.0.0.1:${HOST_PORT}/health"
if command -v curl >/dev/null 2>&1; then
  curl -sS "http://127.0.0.1:${HOST_PORT}/health" || true
  echo
else
  echo "(curl not found — open the URL in a browser)"
fi
