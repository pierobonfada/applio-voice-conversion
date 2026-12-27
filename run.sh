#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPLIO_DIR="${APPLIO_ROOT:-$ROOT_DIR/Applio}"
PORT="${PORT:-7860}"
HOST="${HOST:-0.0.0.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    -h|--help)
      echo "Uso: $0 [--port 7860] [--host 0.0.0.0]"
      exit 0
      ;;
    *)
      echo "[ERRO] Argumento inválido: $1"
      echo "Uso: $0 [--port 7860] [--host 0.0.0.0]"
      exit 1
      ;;
  esac
done

if [[ ! -x "$APPLIO_DIR/.venv/bin/python" ]]; then
  echo "[ERRO] Ambiente não encontrado em $APPLIO_DIR/.venv"
  echo "Execute primeiro o instalador: ./install.sh"
  exit 1
fi

export APPLIO_ROOT="$APPLIO_DIR"
export PYTHONPATH="$ROOT_DIR:$APPLIO_DIR:${PYTHONPATH:-}"

echo "Iniciando Applio Voice Studio em http://127.0.0.1:${PORT} (bind ${HOST}:${PORT})..."
exec "$APPLIO_DIR/.venv/bin/python" -m uvicorn studio.server:app --host "$HOST" --port "$PORT"
