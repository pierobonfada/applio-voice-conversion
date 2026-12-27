#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Applio Voice Studio — Instalador Completo (Linux)
# Baixa e configura todas as dependências:
#   1. Pacotes do sistema (git, ffmpeg, compiladores, libsndfile, portaudio, curl)
#   2. Gerenciador Python `uv`
#   3. Repositório oficial IAHispano/Applio (em ./Applio)
#   4. Ambiente Python 3.12 + PyTorch (CUDA 12.8 ou CPU) + dependências do Applio
#   5. Ambiente isolado Python 3.12 + audio-separator (UVR5 / MelBand Roformer / Demucs)
#   6. Modelos base: RMVPE, FCPE, SwiftF0, ContentVec, RVC v2 48kHz e DeepFilterNet3
#
# Uso:
#   ./install.sh                  # Instalação completa (auto-detecta GPU NVIDIA)
#   ./install.sh --cpu            # Força instalação em modo CPU
#   ./install.sh --with-roformer  # Também pré-baixa os modelos MelBand Roformer (~900 MB)
#   ./install.sh --skip-system    # Pula instalação de pacotes via apt/pacman/dnf
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPLIO_DIR="${APPLIO_ROOT:-$ROOT_DIR/Applio}"
APPLIO_REPO_URL="${APPLIO_REPO_URL:-https://github.com/IAHispano/Applio.git}"

FORCE_CPU=0
WITH_ROFORMER=0
SKIP_SYSTEM=0

for arg in "$@"; do
  case "$arg" in
    --cpu) FORCE_CPU=1 ;;
    --with-roformer) WITH_ROFORMER=1 ;;
    --skip-system) SKIP_SYSTEM=1 ;;
    -h|--help)
      sed -n '3,22p' "$0"
      exit 0
      ;;
    *)
      echo "[ERRO] Opção desconhecida: $arg (use --help para ver as opções)"
      exit 1
      ;;
  esac
done

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log()  { echo -e "${GREEN}[$(date '+%H:%M:%S')]${NC} $*"; }
warn() { echo -e "${YELLOW}[AVISO]${NC} $*"; }
err()  { echo -e "${RED}[ERRO]${NC} $*" >&2; }

SUDO=""
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    warn "Executando sem root e sem 'sudo'; a instalação de pacotes do sistema pode falhar."
  fi
fi

# ------------------------------------------------------------------------------
# 1. Dependências do sistema operacional
# ------------------------------------------------------------------------------
install_system_deps() {
  if [[ "$SKIP_SYSTEM" -eq 1 ]]; then
    log "Pulando instalação de pacotes do sistema (--skip-system)."
    return
  fi

  log "1/6 — Instalando dependências do sistema (ffmpeg, git, compiladores, áudio)..."
  if command -v apt-get >/dev/null 2>&1; then
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get update
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git build-essential ffmpeg curl ca-certificates libsndfile1 portaudio19-dev unzip
  elif command -v pacman >/dev/null 2>&1; then
    $SUDO pacman -Sy --noconfirm --needed \
      git base-devel ffmpeg curl ca-certificates libsndfile portaudio unzip
  elif command -v dnf >/dev/null 2>&1; then
    $SUDO dnf install -y \
      git @development-tools ffmpeg curl ca-certificates libsndfile portaudio-devel unzip
  else
    warn "Gerenciador de pacotes não reconhecido. Certifique-se de ter: git, ffmpeg, gcc/g++, curl, libsndfile e portaudio."
  fi
}

# ------------------------------------------------------------------------------
# 2. Instalar uv (gerenciador Python ultrarrápido)
# ------------------------------------------------------------------------------
install_uv() {
  export PATH="$HOME/.local/bin:$PATH"
  if command -v uv >/dev/null 2>&1; then
    log "2/6 — uv já instalado: $(uv --version)"
    return
  fi

  log "2/6 — Instalando uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    err "Não foi possível localizar o binário 'uv' após a instalação."
    exit 1
  fi
  log "uv instalado: $(uv --version)"
}

# ------------------------------------------------------------------------------
# 3. Clonar ou atualizar o Applio (IAHispano/Applio)
# ------------------------------------------------------------------------------
setup_applio_repo() {
  if [[ -d "$APPLIO_DIR/.git" ]]; then
    log "3/6 — Repositório Applio já existe em $APPLIO_DIR (mantendo instalação atual)."
  else
    log "3/6 — Clonando IAHispano/Applio em $APPLIO_DIR..."
    git clone --depth 1 "$APPLIO_REPO_URL" "$APPLIO_DIR"
  fi
  mkdir -p "$APPLIO_DIR/datasets" "$APPLIO_DIR/input_audio" "$APPLIO_DIR/output_audio" \
           "$APPLIO_DIR/studio_projects" "$APPLIO_DIR/models/separator"
}

# ------------------------------------------------------------------------------
# 4. Ambiente principal do Applio (.venv com Python 3.12 + PyTorch CUDA/CPU)
# ------------------------------------------------------------------------------
detect_gpu() {
  if [[ "$FORCE_CPU" -eq 1 ]]; then
    echo "cpu"
  elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "cuda"
  else
    echo "cpu"
  fi
}

install_applio_venv() {
  local mode="$1"
  export UV_HTTP_TIMEOUT=300
  log "4/6 — Criando ambiente Python 3.12 do Applio (modo: ${mode^^})..."
  cd "$APPLIO_DIR"
  uv venv .venv --python 3.12
  uv pip install --python .venv/bin/python python-ffmpeg

  if [[ "$mode" == "cuda" ]]; then
    uv pip install --python .venv/bin/python -r requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      --index-strategy unsafe-best-match
  else
    uv pip install --python .venv/bin/python -r requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      --index-strategy unsafe-best-match
  fi
}

# ------------------------------------------------------------------------------
# 5. Ambiente isolado de separação vocal (.venv-sep com audio-separator)
# ------------------------------------------------------------------------------
install_separator_venv() {
  local mode="$1"
  export UV_HTTP_TIMEOUT=300
  log "5/6 — Criando ambiente isolado de separação vocal (.venv-sep, modo: ${mode^^})..."
  cd "$APPLIO_DIR"
  uv venv .venv-sep --python 3.12

  if [[ "$mode" == "cuda" ]]; then
    uv pip install --python .venv-sep/bin/python torch torchaudio \
      --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python .venv-sep/bin/python "audio-separator[gpu]"
  else
    uv pip install --python .venv-sep/bin/python torch torchaudio \
      --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python .venv-sep/bin/python "audio-separator[cpu]"
  fi
}

# ------------------------------------------------------------------------------
# 6. Baixar modelos base (RMVPE, FCPE, ContentVec, RVC v2 48k, DeepFilterNet3)
# ------------------------------------------------------------------------------
download_models() {
  log "6/6 — Baixando modelos base do Applio (RMVPE, FCPE, ContentVec, RVC v2 48k e DeepFilterNet3)..."
  cd "$APPLIO_DIR"

  # Preditores de pitch + embedder ContentVec
  .venv/bin/python core.py prerequisites --no-pretraineds-hifigan --models --no-exe

  # Pré-treino RVC v2 HiFi-GAN 48kHz (G + D) + runtime DeepFilterNet3
  .venv/bin/python - <<'PY'
from backend.lib.tools.prerequisites_download import ensure_pretrained
from backend.lib.tools.audio_cleanup import _runtime_assets

print("Verificando pré-treino RVC v2 HiFi-GAN 48 kHz...", flush=True)
g, d = ensure_pretrained("HiFi-GAN", 48000)
print(f"OK: {g} | {d}", flush=True)

print("Verificando runtime DeepFilterNet3...", flush=True)
exe, mdl = _runtime_assets()
print(f"OK: {exe} | {mdl}", flush=True)
PY

  if [[ "$WITH_ROFORMER" -eq 1 ]]; then
    log "Pré-baixando modelo MelBand Roformer Vocals (~900 MB)..."
    .venv-sep/bin/python - <<'PY'
from pathlib import Path
from audio_separator.separator import Separator

sep = Separator(model_file_dir=str(Path("models/separator").resolve()))
sep.load_model("vocals_mel_band_roformer.ckpt")
print("MelBand Roformer Vocals pronto em models/separator/", flush=True)
PY
  fi
}

# ------------------------------------------------------------------------------
# Verificação final
# ------------------------------------------------------------------------------
verify_install() {
  log "Validando instalação..."
  export APPLIO_ROOT="$APPLIO_DIR"
  export PYTHONPATH="$ROOT_DIR:$APPLIO_DIR:${PYTHONPATH:-}"

  "$APPLIO_DIR/.venv/bin/python" - <<'PY'
import torch, fastapi, uvicorn
from studio.server import app
from studio.pipeline import get_system_info

info = get_system_info()
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {info['gpu_name']}")
print(f"Applio pronto: {info['applio_ready']} | Separator pronto: {info['separator_ready']}")
assert info["applio_ready"] and info["separator_ready"], "Ambientes não encontrados!"
PY
}

main() {
  install_system_deps
  install_uv
  setup_applio_repo

  local hw_mode
  hw_mode="$(detect_gpu)"
  if [[ "$hw_mode" == "cuda" ]]; then
    log "GPU NVIDIA detectada — instalando suporte CUDA 12.8."
  else
    warn "Nenhuma GPU NVIDIA detectada (ou --cpu informado) — instalando em modo CPU."
  fi

  install_applio_venv "$hw_mode"
  install_separator_venv "$hw_mode"
  download_models
  verify_install

  echo
  log "======================================================================"
  log " Instalação concluída com sucesso!"
  log " Para iniciar a interface na porta 7860, execute:"
  log "   ./run.sh"
  log " E acesse: http://127.0.0.1:7860"
  log "======================================================================"
}

main "$@"
