# Applio Voice Studio (RVC v2 / HSVC)

Interface web em português (porta **7860**) construída sobre o [Applio](https://github.com/IAHispano/Applio) (fork do **RVC v2**) para preparar áudios, treinar modelos de voz personalizados e converter sua voz na voz treinada com qualidade de estúdio.

## Recursos

- **Upload múltiplo de áudio e vídeo** (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.mp4`, `.mkv`, `.webm`, `.mov`) com barra de progresso e players comparativos (*Original vs. Tratado*).
- **Extração de voz na GPU** via [`audio-separator`](https://github.com/nomadkaraoke/python-audio-separator) em ambiente isolado:
  - *MelBand Roformer Vocals* (SDR 12.6 — máxima fidelidade)
  - *BS-Roformer Viperx 1297*
  - *Demucs v4 Fine-Tuned*
- **Limpeza de fundo e eco:**
  - *MelBand Roformer De-Reverb* (suave ou forte)
  - *DeepFilterNet3* + soft noise gate
  - *MelBand Roformer Denoise* (GPU) ou filtro espectral leve via FFmpeg
- **Normalização automática:** filtro passa-alta (`75 Hz`), corte inteligente de silêncios longos e normalização **EBU R128 em 2 passagens (`-16 LUFS`)** em WAV mono 48 kHz.
- **Treinamento RVC v2 / HSVC na GPU:**
  - Pré-processamento, extração de pitch (**RMVPE** / FCPE / CREPE), embeddings (`ContentVec` / `Spin v2`), índice **FAISS (`.index`)** e treino completo com monitoramento ao vivo.
  - **Modo econômico ativado por padrão:** mantém apenas o modelo final (`.pth` + `.index`, ~115 MB) e limpa automaticamente os checkpoints temporários (`G_*`, `D_*`, slices e caches).
- **Conversão de voz (upload ou microfone):**
  - Ajuste de tom (`-12` a `+12` semitons), força do timbre (`index_rate`), proteção de consoantes (`protect`), envelope de volume e exportação padrão em **MP3 320 kbps** (além de WAV e FLAC).
- **Exportar e Importar modelos:**
  - Empacota `.pth` + `.index` + metadados em um único `.zip` para backup/compartilhamento e permite reimportar `.zip` ou `.pth` + `.index` soltos com 1 clique.

## Requisitos

- **Sistema:** Linux (Ubuntu/Debian, Arch/CachyOS ou Fedora)
- **GPU recomendada:** NVIDIA com CUDA (ex.: RTX 3060 12 GB ou superior) — modo CPU também suportado com `--cpu`
- **Espaço em disco:** ~12–15 GB livres para ambientes Python, PyTorch CUDA e modelos base

## Instalação Rápida

```bash
git clone git@github.com:pierobonfada/applio-voice-conversion.git
cd applio-voice-conversion
chmod +x install.sh run.sh
./install.sh
```

### Opções do instalador

- `./install.sh` — instala dependências do sistema, `uv`, clona o Applio, cria os ambientes Python 3.12 (CUDA automático se houver GPU NVIDIA) e baixa RMVPE, FCPE, ContentVec, pré-treino RVC v2 48 kHz e DeepFilterNet3.
- `./install.sh --with-roformer` — além do acima, já pré-baixa o modelo `vocals_mel_band_roformer.ckpt` (~900 MB) para extração vocal imediata.
- `./install.sh --cpu` — força instalação sem CUDA.
- `./install.sh --skip-system` — pula `apt`/`pacman`/`dnf` se você já tiver `git`, `ffmpeg`, `gcc`, `libsndfile` e `portaudio` instalados.

## Como Usar

Inicie o servidor na porta **7860**:

```bash
./run.sh
```

*(Opcional: `./run.sh --port 8080` ou `PORT=8080 ./run.sh`)*

Depois abra no navegador: **http://127.0.0.1:7860**

1. **Aba 1 — Dataset & Treino:** dê um nome ao modelo, envie de 5 a 20 minutos de áudio/vídeo da voz alvo, escolha o preset de extração/limpeza e clique em **Executar Tudo** (ou *Só Preparar Áudios* para ouvir antes de treinar).
2. **Aba 2 — Converter Minha Voz:** selecione o modelo treinado, envie seu áudio ou grave pelo microfone, ajuste o pitch/timbre e baixe o **MP3 320 kbps**.
3. **Aba 3 — Modelos & Histórico:** gerencie modelos treinados, exporte em `.zip`, importe modelos externos e ouça/baixe suas conversões anteriores.

## Estrutura do Projeto

```text
applio-voice-conversion/
├── install.sh          # Instalador completo de dependências e modelos base
├── run.sh              # Inicializador do serviço web (porta 7860)
├── studio/
│   ├── pipeline.py     # Pipeline de áudio (FFmpeg, audio-separator, DeepFilterNet3) e integração Applio
│   ├── server.py       # API FastAPI (upload, jobs, conversão MP3 320k, export/import)
│   └── static/         # Interface web em português (HTML/CSS/JS)
└── Applio/             # Clonado automaticamente pelo install.sh (ignorado pelo git)
```
