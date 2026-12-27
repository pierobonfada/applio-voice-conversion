"""Audio extraction, cleaning, normalization, Applio training, and voice conversion pipeline."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

def _resolve_applio_root() -> Path:
    env_root = os.environ.get("APPLIO_ROOT")
    if env_root:
        return Path(env_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / "Applio" / "core.py").is_file():
        return (repo_root / "Applio").resolve()
    if (repo_root / "core.py").is_file():
        return repo_root.resolve()
    return (repo_root / "Applio").resolve()


APPLIO_ROOT = _resolve_applio_root()
APPLIO_PYTHON = APPLIO_ROOT / ".venv" / "bin" / "python"
SEP_BIN = APPLIO_ROOT / ".venv-sep" / "bin" / "audio-separator"
SEP_MODELS_DIR = APPLIO_ROOT / "models" / "separator"
PROJECTS_DIR = APPLIO_ROOT / "studio_projects"
OUTPUTS_DIR = APPLIO_ROOT / "output_audio"
LOGS_DIR = APPLIO_ROOT / "logs"

ALLOWED_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
    ".mp4", ".mkv", ".webm", ".mov", ".avi",
}

VOCAL_MODELS = {
    "mel_roformer": {
        "file": "vocals_mel_band_roformer.ckpt",
        "stem": "Vocals",
        "label": "MelBand Roformer Vocals (Máxima fidelidade — SDR 12.6)",
    },
    "bs_roformer": {
        "file": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "stem": "Vocals",
        "label": "BS-Roformer Viperx 1297 (Excelente para música complexa)",
    },
    "demucs_ft": {
        "file": "htdemucs_ft.yaml",
        "stem": "Vocals",
        "label": "Demucs v4 Fine-Tuned (Mais rápido)",
    },
}

DEREVERB_MODELS = {
    "soft": {
        "file": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        "stem": "noreverb",
        "label": "MelBand Roformer De-Reverb Suave (Preserva timbre)",
    },
    "strong": {
        "file": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        "stem": "noreverb",
        "label": "MelBand Roformer De-Reverb Forte (Salas com muito eco)",
    },
}

ROFORMER_DENOISE_MODEL = {
    "file": "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
    "stem": "dry",
}

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def sanitize_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_-")
    if not cleaned or not NAME_RE.match(cleaned):
        raise ValueError(
            "Nome inválido. Use apenas letras, números, hífen (-) ou underscore (_)."
        )
    return cleaned


def safe_filename(filename: str) -> str:
    base = Path(filename or "audio.wav").name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._-") or "audio"
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Formato não suportado: '{ext}'. Use áudio ou vídeo padrão.")
    return f"{stem}{ext}"


def ensure_project_dirs(project_name: str) -> dict[str, Path]:
    name = sanitize_project_name(project_name)
    root = PROJECTS_DIR / name
    dirs = {
        "root": root,
        "raw": root / "raw",
        "extracted": root / "extracted",
        "cleaned": root / "cleaned",
        "dataset": root / "dataset",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    SEP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return dirs


def ffprobe_info(path: Path) -> dict[str, Any]:
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration,size:stream=sample_rate,channels",
            "-select_streams", "a:0",
            "-of", "json",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            return {"duration": 0.0, "sample_rate": 0, "channels": 0, "size": path.stat().st_size}
        data = json.loads(res.stdout)
        fmt = data.get("format", {})
        streams = data.get("streams", [{}])
        st = streams[0] if streams else {}
        return {
            "duration": round(float(fmt.get("duration") or 0.0), 2),
            "sample_rate": int(st.get("sample_rate") or 0),
            "channels": int(st.get("channels") or 0),
            "size": int(fmt.get("size") or path.stat().st_size),
        }
    except Exception:
        return {
            "duration": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "size": path.stat().st_size if path.exists() else 0,
        }


def list_project_files(project_name: str) -> dict[str, Any]:
    dirs = ensure_project_dirs(project_name)
    result: dict[str, Any] = {
        "name": sanitize_project_name(project_name),
        "raw": [],
        "dataset": [],
        "raw_total_duration": 0.0,
        "dataset_total_duration": 0.0,
    }
    for stage in ("raw", "dataset"):
        items = []
        total_dur = 0.0
        for f in sorted(dirs[stage].iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            info = ffprobe_info(f)
            total_dur += info["duration"]
            items.append(
                {
                    "name": f.name,
                    "duration": info["duration"],
                    "sample_rate": info["sample_rate"],
                    "channels": info["channels"],
                    "size_mb": round(info["size"] / (1024 * 1024), 2),
                    "url": f"/api/projects/{result['name']}/audio/{stage}/{f.name}",
                }
            )
        result[stage] = items
        result[f"{stage}_total_duration"] = round(total_dur, 2)

    meta_path = dirs["root"] / "meta.json"
    if meta_path.is_file():
        try:
            result["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            result["meta"] = {}
    else:
        result["meta"] = {}

    return result


def list_all_projects() -> list[dict[str, Any]]:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    projects = []
    for p in sorted(PROJECTS_DIR.iterdir()):
        if p.is_dir() and not p.name.startswith("."):
            try:
                projects.append(list_project_files(p.name))
            except Exception:
                continue
    return projects


def discover_trained_models() -> list[dict[str, Any]]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    models = []
    for exp_dir in sorted(LOGS_DIR.iterdir()):
        if not exp_dir.is_dir():
            continue
        index_files = sorted(exp_dir.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
        index_path = str(index_files[0]) if index_files else ""

        pth_files = []
        for pth in exp_dir.glob("*.pth"):
            n = pth.name
            if n.startswith(("G_", "D_", "f0G", "f0D")):
                continue
            pth_files.append(pth)
        pth_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        for pth in pth_files:
            st = pth.stat()
            arch = "HSVC" if (exp_dir / "hsvc_prepared").is_dir() else "RVC v2"
            models.append(
                {
                    "id": f"{exp_dir.name}/{pth.name}",
                    "project": exp_dir.name,
                    "name": pth.name,
                    "architecture": arch,
                    "pth_path": str(pth),
                    "index_path": index_path,
                    "has_index": bool(index_path),
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                    "mtime": st.st_mtime,
                }
            )
    models.sort(key=lambda m: m["mtime"], reverse=True)
    return models


def export_model_zip(pth_path: str) -> tuple[Path, str]:
    """Package a trained model (.pth + optional .index + metadata) into a temporary zip file."""
    pth = Path(pth_path).resolve()
    logs_root = LOGS_DIR.resolve()
    if logs_root not in pth.parents or not pth.is_file() or pth.suffix.lower() != ".pth":
        raise FileNotFoundError("Arquivo de modelo .pth não encontrado.")

    exp_dir = pth.parent
    project = exp_dir.name
    index_files = sorted(exp_dir.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
    index_file = index_files[0] if index_files else None
    arch = "HSVC" if (exp_dir / "hsvc_prepared").is_dir() else "RVC v2"

    fd, tmp_zip_str = tempfile.mkstemp(prefix=f"applio-export-{project}-", suffix=".zip")
    os.close(fd)
    tmp_zip = Path(tmp_zip_str)

    manifest = {
        "project": project,
        "pth_name": pth.name,
        "index_name": index_file.name if index_file else "",
        "architecture": arch,
        "exported_at": datetime.now().isoformat(),
    }

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(pth, arcname=pth.name)
        if index_file and index_file.is_file():
            zf.write(index_file, arcname=index_file.name)
        for meta_name in ("config.json", "model_info.json"):
            meta_file = exp_dir / meta_name
            if meta_file.is_file():
                zf.write(meta_file, arcname=meta_name)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))

    download_name = f"{project}_voice_model.zip"
    return tmp_zip, download_name


def import_model_files(uploaded_paths: list[Path], model_name: str = "") -> dict[str, Any]:
    """Import a voice model from a .zip bundle or standalone .pth (+ optional .index) files."""
    if not uploaded_paths:
        raise ValueError("Envie um arquivo .zip ou arquivos .pth / .index.")

    with tempfile.TemporaryDirectory(prefix="applio-import-") as tmp_dir_str:
        stage_dir = Path(tmp_dir_str)
        collected_pths: list[Path] = []
        collected_indexes: list[Path] = []
        collected_meta: dict[str, Path] = {}
        manifest_project = ""

        for src in uploaded_paths:
            ext = src.suffix.lower()
            if ext == ".zip":
                if not zipfile.is_zipfile(src):
                    raise ValueError(f"Arquivo '{src.name}' não é um ZIP válido.")
                extract_sub = stage_dir / f"zip_{uuid.uuid4().hex[:6]}"
                extract_sub.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(src, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        member_name = Path(info.filename).name
                        if not member_name or member_name.startswith(".") or "__MACOSX" in info.filename:
                            continue
                        m_ext = Path(member_name).suffix.lower()
                        if m_ext not in (".pth", ".index", ".json"):
                            continue
                        dest_member = extract_sub / member_name
                        with zf.open(info, "r") as z_in, dest_member.open("wb") as f_out:
                            shutil.copyfileobj(z_in, f_out)

                        if m_ext == ".pth" and not member_name.startswith(("G_", "D_", "f0G", "f0D")):
                            collected_pths.append(dest_member)
                        elif m_ext == ".index":
                            collected_indexes.append(dest_member)
                        elif member_name == "manifest.json":
                            try:
                                mdata = json.loads(dest_member.read_text(encoding="utf-8"))
                                if mdata.get("project"):
                                    manifest_project = str(mdata["project"])
                            except Exception:
                                pass
                        elif member_name in ("config.json", "model_info.json"):
                            collected_meta[member_name] = dest_member
            elif ext == ".pth":
                if src.name.startswith(("G_", "D_", "f0G", "f0D")):
                    raise ValueError(
                        f"'{src.name}' é um checkpoint temporário de treino (G_/D_), não um modelo final de voz."
                    )
                collected_pths.append(src)
            elif ext == ".index":
                collected_indexes.append(src)
            elif src.name in ("config.json", "model_info.json"):
                collected_meta[src.name] = src
            else:
                raise ValueError(
                    f"Arquivo não suportado: '{src.name}'. Envie .zip, .pth e/ou .index."
                )

        if not collected_pths:
            raise ValueError(
                "Nenhum arquivo de modelo final (.pth) encontrado no envio. "
                "Certifique-se de enviar um .zip de modelo ou um arquivo .pth válido."
            )

        # Pick the primary .pth (largest/newest if multiple)
        main_pth = sorted(collected_pths, key=lambda p: p.stat().st_size, reverse=True)[0]
        if main_pth.stat().st_size < 100_000:
            raise ValueError(f"O arquivo '{main_pth.name}' parece corrompido ou muito pequeno.")

        # Derive clean target model/folder name
        raw_target_name = (model_name or "").strip() or manifest_project
        if not raw_target_name:
            if len(uploaded_paths) == 1 and uploaded_paths[0].suffix.lower() == ".zip":
                raw_target_name = re.sub(r"_voice_model$", "", uploaded_paths[0].stem, flags=re.IGNORECASE)
            else:
                raw_target_name = re.sub(r"_\d+e_\d+s$", "", main_pth.stem)
        target_name = sanitize_project_name(raw_target_name or "modelo_importado")

        dest_dir = LOGS_DIR / target_name
        dest_dir.mkdir(parents=True, exist_ok=True)

        dest_pth = dest_dir / main_pth.name
        shutil.copy2(main_pth, dest_pth)

        imported_index = ""
        if collected_indexes:
            main_idx = sorted(collected_indexes, key=lambda p: p.stat().st_size, reverse=True)[0]
            dest_idx = dest_dir / f"{target_name}.index"
            shutil.copy2(main_idx, dest_idx)
            imported_index = dest_idx.name

        for meta_name, meta_path in collected_meta.items():
            shutil.copy2(meta_path, dest_dir / meta_name)

        return {
            "project": target_name,
            "pth_name": dest_pth.name,
            "index_name": imported_index,
            "has_index": bool(imported_index),
        }


def delete_trained_model(pth_path: str) -> dict[str, Any]:
    """Delete a trained .pth file (and remove empty/orphaned model folder if no other .pth remains)."""
    pth = Path(pth_path).resolve()
    logs_root = LOGS_DIR.resolve()
    if logs_root not in pth.parents or not pth.is_file():
        raise FileNotFoundError("Modelo não encontrado.")

    exp_dir = pth.parent
    removed_name = pth.name
    pth.unlink()

    remaining_pths = [
        p for p in exp_dir.glob("*.pth") if not p.name.startswith(("G_", "D_", "f0G", "f0D"))
    ]
    if not remaining_pths:
        shutil.rmtree(exp_dir, ignore_errors=True)
    return {"deleted": removed_name, "project": exp_dir.name}


def list_converted_outputs() -> list[dict[str, Any]]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for f in sorted(OUTPUTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not f.is_file() or f.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            continue
        info = ffprobe_info(f)
        items.append(
            {
                "name": f.name,
                "duration": info["duration"],
                "size_mb": round(info["size"] / (1024 * 1024), 2),
                "modified": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                "url": f"/api/outputs/{f.name}",
            }
        )
    return items


@dataclass
class StageState:
    key: str
    label: str
    status: str = "pending"  # pending | running | done | skipped | error | cancelled
    detail: str = ""


@dataclass
class JobState:
    job_id: str
    project_name: str
    mode: str  # prepare | train | full
    status: str = "running"  # running | completed | failed | cancelled
    progress: float = 0.0
    current_stage: str = ""
    epoch_current: int = 0
    epoch_total: int = 0
    started_at: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    finished_at: Optional[str] = None
    error: Optional[str] = None
    stages: list[StageState] = field(default_factory=list)
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=600))

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "project_name": self.project_name,
            "mode": self.mode,
            "status": self.status,
            "progress": round(self.progress, 1),
            "current_stage": self.current_stage,
            "epoch_current": self.epoch_current,
            "epoch_total": self.epoch_total,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "stages": [
                {"key": s.key, "label": s.label, "status": s.status, "detail": s.detail}
                for s in self.stages
            ],
            "logs": list(self.logs),
        }


class StudioJobManager:
    """Manages a single active GPU pipeline job with real-time logging and clean cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._job: Optional[JobState] = None
        self._proc: Optional[subprocess.Popen] = None
        self._cancel_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def get_status(self) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._job.to_dict() if self._job else None

    def is_running(self) -> bool:
        with self._lock:
            return self._job is not None and self._job.status == "running"

    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            if self._job:
                self._job.logs.append(line)

    def _set_stage(self, key: str, status: str, detail: str = "") -> None:
        with self._lock:
            if not self._job:
                return
            for st in self._job.stages:
                if st.key == key:
                    st.status = status
                    if detail:
                        st.detail = detail
                    break
            if status == "running":
                self._job.current_stage = key

    def _set_progress(self, pct: float) -> None:
        with self._lock:
            if self._job:
                self._job.progress = max(0.0, min(100.0, pct))

    def _update_epoch(self, cur: int, total: int) -> None:
        with self._lock:
            if self._job:
                self._job.epoch_current = cur
                if total > 0:
                    self._job.epoch_total = total

    def stop(self) -> bool:
        self._cancel_event.set()
        with self._lock:
            proc = self._proc
        if proc and proc.poll() is None:
            self._log("Solicitado cancelamento — encerrando processo em execução...")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return True
        return self.is_running()

    def _run_subprocess(
        self,
        cmd: list[str],
        cwd: Optional[Path] = None,
        env_extra: Optional[dict[str, str]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> int:
        if self._cancel_event.is_set():
            raise InterruptedError("Job cancelado pelo usuário.")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if env_extra:
            env.update(env_extra)

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd or APPLIO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        with self._lock:
            self._proc = proc

        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip()
                if not line:
                    continue
                # Filter noisy tqdm carriage updates while keeping meaningful progress
                if "\r" in line:
                    line = line.split("\r")[-1].strip()
                if line:
                    self._log(line)
                    if on_line:
                        on_line(line)
                if self._cancel_event.is_set():
                    break
            proc.wait()
            if self._cancel_event.is_set():
                raise InterruptedError("Job cancelado pelo usuário.")
            return proc.returncode
        finally:
            with self._lock:
                self._proc = None

    def start_job(self, project_name: str, mode: str, options: dict[str, Any]) -> dict[str, Any]:
        name = sanitize_project_name(project_name)
        if self.is_running():
            raise RuntimeError("Já existe um processo em execução. Aguarde concluir ou clique em Parar.")

        dirs = ensure_project_dirs(name)
        if mode in ("prepare", "full"):
            raw_files = [f for f in dirs["raw"].iterdir() if f.is_file() and not f.name.startswith(".")]
            if not raw_files:
                raise ValueError("Envie pelo menos um arquivo de áudio ou vídeo antes de iniciar.")
        if mode == "train":
            ds_files = [f for f in dirs["dataset"].iterdir() if f.is_file() and f.suffix.lower() == ".wav"]
            if not ds_files:
                raise ValueError(
                    "Nenhum áudio preparado encontrado em dataset/. Execute primeiro 'Só Preparar Áudios' ou 'Pipeline Completo'."
                )

        stages: list[StageState] = []
        if mode in ("prepare", "full"):
            stages.extend(
                [
                    StageState("decode", "Decodificar Áudio"),
                    StageState("extract_vocals", "Extrair Voz (Remover Música/Fundo)"),
                    StageState("dereverb", "Remover Eco / Reverb"),
                    StageState("denoise", "Limpar Ruído de Fundo"),
                    StageState("normalize", "Normalizar & Cortar Silêncios"),
                ]
            )
        if mode in ("train", "full"):
            arch = str(options.get("architecture", "RVC")).upper()
            if arch == "HSVC":
                stages.extend(
                    [
                        StageState("hsvc_prepare", "Preparar Dataset HSVC"),
                        StageState("train", "Treinar Modelo HSVC V5"),
                        StageState("index", "Gerar Índice FAISS"),
                    ]
                )
            else:
                stages.extend(
                    [
                        StageState("preprocess", "Pré-processar & Segmentar"),
                        StageState("features", "Extrair Pitch (RMVPE) & Embeddings"),
                        StageState("index", "Gerar Índice FAISS (.index)"),
                        StageState("train", "Treinar Modelo RVC v2"),
                    ]
                )

        self._cancel_event.clear()
        job = JobState(
            job_id=uuid.uuid4().hex[:10],
            project_name=name,
            mode=mode,
            stages=stages,
            epoch_total=int(options.get("total_epoch", 250)) if mode in ("train", "full") else 0,
        )
        with self._lock:
            self._job = job

        self._thread = threading.Thread(
            target=self._worker,
            args=(name, mode, options),
            daemon=True,
        )
        self._thread.start()
        return job.to_dict()

    def _worker(self, project_name: str, mode: str, options: dict[str, Any]) -> None:
        try:
            self._log(f"Iniciando pipeline ({mode}) para o projeto '{project_name}'...")
            if mode in ("prepare", "full"):
                self._run_prepare(project_name, options, weight_max=45.0 if mode == "full" else 100.0)
            if mode in ("train", "full"):
                self._run_train(project_name, options, base_pct=45.0 if mode == "full" else 0.0)

            with self._lock:
                if self._job:
                    self._job.status = "completed"
                    self._job.progress = 100.0
                    self._job.finished_at = datetime.now().strftime("%H:%M:%S")
            self._log("Pipeline concluído com sucesso!")
        except InterruptedError as exc:
            with self._lock:
                if self._job:
                    self._job.status = "cancelled"
                    self._job.error = str(exc)
                    self._job.finished_at = datetime.now().strftime("%H:%M:%S")
                    for st in self._job.stages:
                        if st.status == "running":
                            st.status = "cancelled"
            self._log(f"Cancelado: {exc}")
        except Exception as exc:
            with self._lock:
                if self._job:
                    self._job.status = "failed"
                    self._job.error = str(exc)
                    self._job.finished_at = datetime.now().strftime("%H:%M:%S")
                    for st in self._job.stages:
                        if st.status == "running":
                            st.status = "error"
                            st.detail = str(exc)
            self._log(f"ERRO: {exc}")

    # ------------------------------------------------------------------
    # Stage 1: Extract vocals -> De-reverb -> Denoise -> Normalize
    # ------------------------------------------------------------------
    def _run_prepare(self, project_name: str, options: dict[str, Any], weight_max: float) -> None:
        dirs = ensure_project_dirs(project_name)
        raw_files = sorted(f for f in dirs["raw"].iterdir() if f.is_file() and not f.name.startswith("."))
        n = len(raw_files)

        vocal_mode = str(options.get("vocal_model", "mel_roformer"))
        dereverb_mode = str(options.get("dereverb_model", "off"))
        denoise_mode = str(options.get("denoise_mode", "deepfilter"))
        denoise_strength = float(options.get("denoise_strength", 14.0))
        highpass_hz = int(options.get("highpass_hz", 75))
        target_lufs = float(options.get("target_lufs", -16.0))
        trim_silence = bool(options.get("trim_silence", True))
        target_sr = int(options.get("sample_rate", 48000))
        if target_sr not in (32000, 40000, 44100, 48000):
            target_sr = 48000

        # Clear previous prepared outputs so dataset matches current raw files cleanly
        for d in (dirs["extracted"], dirs["cleaned"], dirs["dataset"]):
            for old in d.iterdir():
                if old.is_file():
                    old.unlink()

        with tempfile.TemporaryDirectory(prefix=f"studio-prep-{project_name}-") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            step_files: list[tuple[str, Path]] = []

            # 1) Decode all raw files to clean 48kHz stereo WAV for separation
            self._set_stage("decode", "running", f"0/{n} arquivos")
            decoded_dir = tmp_root / "01_decoded"
            decoded_dir.mkdir(parents=True, exist_ok=True)
            for idx, raw_path in enumerate(raw_files, start=1):
                stem = f"{idx:02d}_{Path(raw_path.name).stem}"
                wav_out = decoded_dir / f"{stem}.wav"
                self._log(f"[Decodificar {idx}/{n}] {raw_path.name} -> WAV 48kHz")
                rc = self._run_subprocess(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(raw_path),
                        "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                        str(wav_out),
                    ]
                )
                if rc != 0 or not wav_out.is_file():
                    raise RuntimeError(f"Falha ao decodificar '{raw_path.name}' com FFmpeg.")
                step_files.append((stem, wav_out))
                self._set_stage("decode", "running", f"{idx}/{n} arquivos")
                self._set_progress(weight_max * 0.10 * (idx / n))
            self._set_stage("decode", "done", f"{n} arquivo(s) decodificado(s)")

            # 2) Vocal Extraction (UVR5 / Roformer / Demucs on GPU)
            if vocal_mode != "off" and vocal_mode in VOCAL_MODELS:
                model_cfg = VOCAL_MODELS[vocal_mode]
                self._set_stage("extract_vocals", "running", model_cfg["file"])
                next_files: list[tuple[str, Path]] = []
                for idx, (stem, wav_in) in enumerate(step_files, start=1):
                    self._log(f"[Extrair Voz {idx}/{n}] Rodando {model_cfg['file']} na GPU...")
                    out_sub = tmp_root / "02_vocals" / stem
                    out_sub.mkdir(parents=True, exist_ok=True)
                    rc = self._run_subprocess(
                        [
                            str(SEP_BIN),
                            str(wav_in),
                            "--model_filename", model_cfg["file"],
                            "--model_file_dir", str(SEP_MODELS_DIR),
                            "--output_dir", str(out_sub),
                            "--output_format", "WAV",
                            "--single_stem", model_cfg["stem"],
                        ]
                    )
                    if rc != 0:
                        raise RuntimeError(f"Falha na extração vocal de '{wav_in.name}'.")
                    produced = self._pick_separated_wav(out_sub, preferred_tokens=("vocals", "vocal"))
                    saved_voc = dirs["extracted"] / f"{stem}_vocals.wav"
                    shutil.copy2(produced, saved_voc)
                    next_files.append((stem, saved_voc))
                    self._set_stage("extract_vocals", "running", f"{idx}/{n} ({model_cfg['file']})")
                    self._set_progress(weight_max * (0.10 + 0.35 * (idx / n)))
                step_files = next_files
                self._set_stage("extract_vocals", "done", f"Voz extraída de {n} arquivo(s)")
            else:
                self._set_stage("extract_vocals", "skipped", "Desativado")
                self._set_progress(weight_max * 0.45)

            # 3) De-Reverb / Echo Removal (optional GPU Roformer)
            if dereverb_mode != "off" and dereverb_mode in DEREVERB_MODELS:
                dr_cfg = DEREVERB_MODELS[dereverb_mode]
                self._set_stage("dereverb", "running", dr_cfg["file"])
                next_files = []
                for idx, (stem, wav_in) in enumerate(step_files, start=1):
                    self._log(f"[De-Reverb {idx}/{n}] Removendo eco/reverb com {dr_cfg['file']}...")
                    out_sub = tmp_root / "03_dereverb" / stem
                    out_sub.mkdir(parents=True, exist_ok=True)
                    rc = self._run_subprocess(
                        [
                            str(SEP_BIN),
                            str(wav_in),
                            "--model_filename", dr_cfg["file"],
                            "--model_file_dir", str(SEP_MODELS_DIR),
                            "--output_dir", str(out_sub),
                            "--output_format", "WAV",
                            "--single_stem", dr_cfg["stem"],
                        ]
                    )
                    if rc != 0:
                        raise RuntimeError(f"Falha no De-Reverb de '{wav_in.name}'.")
                    produced = self._pick_separated_wav(out_sub, preferred_tokens=("noreverb", "no_reverb", "dry"))
                    next_files.append((stem, produced))
                    self._set_stage("dereverb", "running", f"{idx}/{n}")
                    self._set_progress(weight_max * (0.45 + 0.20 * (idx / n)))
                step_files = next_files
                self._set_stage("dereverb", "done", f"Eco/reverb removido ({n} arquivo(s))")
            else:
                self._set_stage("dereverb", "skipped", "Desativado")
                self._set_progress(weight_max * 0.65)

            # 4) Background Denoising (DeepFilterNet3 / Roformer Denoise / FFmpeg light)
            if denoise_mode != "off":
                self._set_stage("denoise", "running", denoise_mode)
                next_files = []
                denoise_dir = tmp_root / "04_denoised"
                denoise_dir.mkdir(parents=True, exist_ok=True)
                for idx, (stem, wav_in) in enumerate(step_files, start=1):
                    if denoise_mode == "roformer_denoise":
                        self._log(f"[Limpar Ruído {idx}/{n}] Rodando MelBand Roformer Denoise na GPU...")
                        out_sub = denoise_dir / stem
                        out_sub.mkdir(parents=True, exist_ok=True)
                        rc = self._run_subprocess(
                            [
                                str(SEP_BIN),
                                str(wav_in),
                                "--model_filename", ROFORMER_DENOISE_MODEL["file"],
                                "--model_file_dir", str(SEP_MODELS_DIR),
                                "--output_dir", str(out_sub),
                                "--output_format", "WAV",
                                "--single_stem", ROFORMER_DENOISE_MODEL["stem"],
                            ]
                        )
                        if rc != 0:
                            raise RuntimeError(f"Falha no Denoise Roformer de '{wav_in.name}'.")
                        out_wav = self._pick_separated_wav(out_sub, preferred_tokens=("dry",))
                    else:
                        out_wav = denoise_dir / f"{stem}_clean.wav"
                        applio_mode = "speech" if denoise_mode == "deepfilter" else "light"
                        self._log(
                            f"[Limpar Ruído {idx}/{n}] Rodando limpeza '{applio_mode}' ({denoise_strength:g} dB)..."
                        )
                        helper_code = (
                            "import sys, soundfile as sf; "
                            "from backend.lib.tools.audio_cleanup import cleanup_audio, apply_soft_noise_gate; "
                            "audio, sr = sf.read(sys.argv[1], dtype='float32'); "
                            "clean = cleanup_audio(audio, sr, mode=sys.argv[3], strength=float(sys.argv[4])); "
                            "clean = apply_soft_noise_gate(clean, sr, threshold_db=-48.0); "
                            "sf.write(sys.argv[2], clean, sr, subtype='PCM_16')"
                        )
                        rc = self._run_subprocess(
                            [
                                str(APPLIO_PYTHON),
                                "-c", helper_code,
                                str(wav_in),
                                str(out_wav),
                                applio_mode,
                                str(denoise_strength),
                            ]
                        )
                        if rc != 0 or not out_wav.is_file():
                            raise RuntimeError(f"Falha na limpeza de ruído de '{wav_in.name}'.")

                    saved_clean = dirs["cleaned"] / f"{stem}_clean.wav"
                    shutil.copy2(out_wav, saved_clean)
                    next_files.append((stem, saved_clean))
                    self._set_stage("denoise", "running", f"{idx}/{n} ({denoise_mode})")
                    self._set_progress(weight_max * (0.65 + 0.20 * (idx / n)))
                step_files = next_files
                self._set_stage("denoise", "done", f"Ruído limpo ({denoise_mode})")
            else:
                self._set_stage("denoise", "skipped", "Desativado")
                self._set_progress(weight_max * 0.85)

            # 5) Normalization (High-pass + optional silence trim + 2-pass EBU R128 loudnorm -> mono WAV)
            self._set_stage("normalize", "running", f"0/{n} arquivos")
            total_clean_sec = 0.0
            for idx, (stem, wav_in) in enumerate(step_files, start=1):
                final_wav = dirs["dataset"] / f"{stem}.wav"
                self._log(
                    f"[Normalizar {idx}/{n}] Passa-alta {highpass_hz}Hz + Loudnorm {target_lufs:g} LUFS -> {target_sr} Hz mono"
                )
                self._normalize_wav(
                    wav_in=wav_in,
                    wav_out=final_wav,
                    sample_rate=target_sr,
                    highpass_hz=highpass_hz,
                    target_lufs=target_lufs,
                    trim_silence=trim_silence,
                )
                info = ffprobe_info(final_wav)
                total_clean_sec += info["duration"]
                self._set_stage("normalize", "running", f"{idx}/{n} ({round(total_clean_sec, 1)}s úteis)")
                self._set_progress(weight_max * (0.85 + 0.15 * (idx / n)))

            if total_clean_sec < 2.0:
                raise RuntimeError(
                    "O áudio resultante após limpeza/corte de silêncio ficou muito curto (< 2s). "
                    "Tente desativar 'Cortar silêncios' ou reduzir a agressividade da limpeza."
                )

            meta = {
                "last_prepared_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "clean_duration_sec": round(total_clean_sec, 2),
                "sample_rate": target_sr,
                "vocal_model": vocal_mode,
                "dereverb_model": dereverb_mode,
                "denoise_mode": denoise_mode,
                "target_lufs": target_lufs,
                "trim_silence": trim_silence,
            }
            (dirs["root"] / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self._set_stage(
                "normalize",
                "done",
                f"{n} arquivo(s) normalizado(s) — {round(total_clean_sec / 60, 2)} min ({round(total_clean_sec, 1)}s)",
            )

    @staticmethod
    def _pick_separated_wav(out_dir: Path, preferred_tokens: tuple[str, ...]) -> Path:
        wavs = sorted(out_dir.glob("*.wav"))
        if not wavs:
            raise RuntimeError(f"audio-separator não gerou arquivo WAV em {out_dir}")
        for tok in preferred_tokens:
            for w in wavs:
                if tok in w.name.lower():
                    return w
        return wavs[0]

    def _normalize_wav(
        self,
        wav_in: Path,
        wav_out: Path,
        sample_rate: int,
        highpass_hz: int,
        target_lufs: float,
        trim_silence: bool,
    ) -> None:
        pre_filters = []
        if highpass_hz > 0:
            pre_filters.append(f"highpass=f={highpass_hz}")
        if trim_silence:
            # Gentle silence trimming: keep natural pauses up to 0.45s, remove long dead air below -42 dB
            pre_filters.append(
                "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-42dB:"
                "stop_periods=-1:stop_duration=0.45:stop_threshold=-42dB"
            )
        pre_chain = ",".join(pre_filters)

        # Pass 1: measure loudness
        measure_filter = (
            f"{pre_chain},loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json"
            if pre_chain
            else f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json"
        )
        probe = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-y",
                "-i", str(wav_in),
                "-af", measure_filter,
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )

        loudnorm_pass2 = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr, re.DOTALL)
        if m:
            try:
                stats = json.loads(m.group(0))
                if all(
                    stats.get(k) not in (None, "-inf", "inf", "nan")
                    for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
                ):
                    loudnorm_pass2 = (
                        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:"
                        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                        f"offset={stats['target_offset']}:linear=true"
                    )
            except Exception:
                pass

        full_chain = f"{pre_chain},{loudnorm_pass2}" if pre_chain else loudnorm_pass2
        rc = self._run_subprocess(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(wav_in),
                "-af", full_chain,
                "-ar", str(sample_rate),
                "-ac", "1",
                "-c:a", "pcm_s16le",
                str(wav_out),
            ]
        )
        if rc != 0 or not wav_out.is_file():
            raise RuntimeError(f"Falha ao normalizar '{wav_in.name}'.")

        # Safety fallback: if aggressive silence trim wiped almost everything, retry without silence trim
        if trim_silence and ffprobe_info(wav_out)["duration"] < 1.0:
            self._log("Aviso: corte de silêncio removeu áudio demais; repetindo normalização sem corte...")
            self._normalize_wav(
                wav_in=wav_in,
                wav_out=wav_out,
                sample_rate=sample_rate,
                highpass_hz=highpass_hz,
                target_lufs=target_lufs,
                trim_silence=False,
            )

    # ------------------------------------------------------------------
    # Stage 2: Applio Preprocess -> Feature Extract -> Index -> Train
    # ------------------------------------------------------------------
    def _run_train(self, project_name: str, options: dict[str, Any], base_pct: float) -> None:
        dirs = ensure_project_dirs(project_name)
        dataset_dir = dirs["dataset"]
        arch = str(options.get("architecture", "RVC")).upper()
        vocoder = str(options.get("vocoder", "HiFi-GAN"))
        sample_rate = int(options.get("sample_rate", 48000))
        f0_method = str(options.get("f0_method", "rmvpe"))
        embedder_model = str(options.get("embedder_model", "contentvec"))
        total_epoch = int(options.get("total_epoch", 250))
        save_only_final = bool(options.get("save_only_final", True))
        save_every_epoch = (
            min(100, total_epoch)
            if save_only_final
            else max(1, min(int(options.get("save_every_epoch", 25)), total_epoch))
        )
        batch_size = int(options.get("batch_size", 8))
        cpu_cores = min(8, os.cpu_count() or 4)
        span = 100.0 - base_pct

        # Validate vocoder + sample rate compatibility
        if arch == "RVC" and vocoder == "RefineGAN" and sample_rate not in (24000, 32000):
            self._log("Nota: RefineGAN usa pré-treino de 32 kHz; ajustando sample rate para 32000 Hz.")
            sample_rate = 32000
        if arch == "RVC" and sample_rate not in (32000, 40000, 48000):
            sample_rate = 48000

        epoch_re = re.compile(r"epoch\s*[:#=]\s*(\d+)(?:\s*/\s*(\d+))?", re.IGNORECASE)

        def on_train_line(line: str) -> None:
            m = epoch_re.search(line)
            if m:
                cur = int(m.group(1))
                tot = int(m.group(2)) if m.group(2) else total_epoch
                self._update_epoch(cur, tot)
                frac = min(1.0, cur / max(1, tot))
                self._set_progress(base_pct + span * (0.20 + 0.80 * frac))
                self._set_stage("train", "running", f"Época {cur}/{tot}")

        if arch == "HSVC":
            self._set_stage("hsvc_prepare", "running", "Preparando slices & features HSVC...")
            self._log(f"[HSVC Prepare] dataset={dataset_dir}, sr={sample_rate}, f0={f0_method}")
            rc = self._run_subprocess(
                [
                    str(APPLIO_PYTHON), "core.py", "hsvc-prepare",
                    "--model-name", project_name,
                    "--dataset-path", str(dataset_dir),
                    "--sample-rate", str(sample_rate),
                    "--cpu-cores", str(cpu_cores),
                    "--gpu", "0",
                    "--f0-method", f0_method if f0_method in ("rmvpe", "rmvpe_high", "swiftf0", "hybrid") else "rmvpe",
                    "--embedder-model", embedder_model if embedder_model in ("contentvec", "spin", "spin-v2") else "spin-v2",
                ]
            )
            if rc != 0:
                raise RuntimeError("Falha no preparo do dataset HSVC.")
            self._set_stage("hsvc_prepare", "done", "Dataset HSVC pronto")
            self._set_progress(base_pct + span * 0.20)

            self._set_stage("train", "running", f"Época 0/{total_epoch}")
            self._log(f"[HSVC Train] Iniciando treinamento ({total_epoch} épocas, batch={batch_size})...")
            hsvc_cmd = [
                str(APPLIO_PYTHON), "core.py", "train",
                "--model-name", project_name,
                "--architecture", "HSVC",
                "--vocoder", "HSVC",
                "--save-every-epoch", str(save_every_epoch),
                "--total-epoch", str(total_epoch),
                "--sample-rate", str(sample_rate),
                "--batch-size", str(batch_size),
                "--gpu", "0",
                "--pretrained",
            ]
            if save_only_final:
                hsvc_cmd.extend(["--save-only-latest", "--save-every-weights"])
            rc = self._run_subprocess(hsvc_cmd, on_line=on_train_line)
            if rc != 0:
                raise RuntimeError("Falha durante o treinamento HSVC.")
            self._set_stage("train", "done", f"{total_epoch} épocas concluídas")

            self._set_stage("index", "running", "Gerando índice FAISS...")
            rc = self._run_subprocess(
                [
                    str(APPLIO_PYTHON), "core.py", "index",
                    "--model-name", project_name,
                    "--index-algorithm", "Auto",
                ]
            )
            if rc != 0:
                self._set_stage("index", "skipped", "Índice opcional não gerado")
            else:
                self._set_stage("index", "done", f"{project_name}.index pronto")
            if save_only_final:
                freed_mb = cleanup_training_artifacts(project_name, keep_only_final=True)
                self._log(
                    f"[Limpeza] Temporários de treino removidos ({freed_mb:.1f} MB liberados). Apenas o modelo final foi mantido."
                )
            return

        # Classic RVC v2 pipeline
        # 1) Preprocess
        self._set_stage("preprocess", "running", "Segmentando áudios para treino...")
        self._log(f"[Preprocess] model={project_name}, sr={sample_rate}, cores={cpu_cores}")
        rc = self._run_subprocess(
            [
                str(APPLIO_PYTHON), "core.py", "preprocess",
                "--model-name", project_name,
                "--dataset-path", str(dataset_dir),
                "--sample-rate", str(sample_rate),
                "--cpu-cores", str(cpu_cores),
                "--cut-preprocess", "Automatic",
                "--normalization-mode", "post",
            ]
        )
        if rc != 0:
            raise RuntimeError("Falha no pré-processamento do Applio.")
        self._set_stage("preprocess", "done", "Áudios segmentados")
        self._set_progress(base_pct + span * 0.07)

        # 2) Feature & F0 Extraction
        self._set_stage("features", "running", f"Extraindo F0 ({f0_method}) + {embedder_model}...")
        self._log(f"[Extract] f0={f0_method}, embedder={embedder_model}, gpu=0")
        rc = self._run_subprocess(
            [
                str(APPLIO_PYTHON), "core.py", "extract",
                "--model-name", project_name,
                "--f0-method", f0_method if f0_method in ("rmvpe", "fcpe", "crepe") else "rmvpe",
                "--cpu-cores", str(cpu_cores),
                "--gpu", "0",
                "--sample-rate", str(sample_rate),
                "--embedder-model", embedder_model,
            ]
        )
        if rc != 0:
            raise RuntimeError("Falha na extração de pitch/features.")
        self._set_stage("features", "done", f"Features ({f0_method} + {embedder_model}) prontas")
        self._set_progress(base_pct + span * 0.15)

        # 3) Generate FAISS index before training so it is ready alongside every checkpoint!
        self._set_stage("index", "running", "Construindo índice FAISS...")
        # Remove stale index if re-training from new dataset
        stale_idx = LOGS_DIR / project_name / f"{project_name}.index"
        if stale_idx.is_file():
            stale_idx.unlink()
        rc = self._run_subprocess(
            [
                str(APPLIO_PYTHON), "core.py", "index",
                "--model-name", project_name,
                "--index-algorithm", "Auto",
            ]
        )
        if rc != 0:
            raise RuntimeError("Falha ao gerar arquivo .index FAISS.")
        self._set_stage("index", "done", f"{project_name}.index gerado")
        self._set_progress(base_pct + span * 0.20)

        # 4) Train RVC v2
        self._set_stage("train", "running", f"Época 0/{total_epoch} ({vocoder})")
        self._log(
            f"[Train RVC v2] vocoder={vocoder}, epochs={total_epoch}, batch={batch_size}, sr={sample_rate}"
        )
        rvc_cmd = [
            str(APPLIO_PYTHON), "core.py", "train",
            "--model-name", project_name,
            "--architecture", "RVC",
            "--vocoder", vocoder,
            "--save-every-epoch", str(save_every_epoch),
            "--total-epoch", str(total_epoch),
            "--sample-rate", str(sample_rate),
            "--batch-size", str(batch_size),
            "--gpu", "0",
            "--pretrained",
        ]
        if save_only_final:
            # --save-only-latest overwrites a single temporary checkpoint;
            # --save-every-weights toggles Click's default=True to False so only the final model is exported.
            rvc_cmd.extend(["--save-only-latest", "--save-every-weights"])
        rc = self._run_subprocess(rvc_cmd, on_line=on_train_line)
        if rc != 0:
            raise RuntimeError("Falha durante o treinamento RVC v2.")
        if save_only_final:
            freed_mb = cleanup_training_artifacts(project_name, keep_only_final=True)
            self._log(
                f"[Limpeza] Temporários de treino removidos ({freed_mb:.1f} MB liberados). Apenas o modelo final (.pth + .index) foi mantido."
            )
        self._set_stage("train", "done", f"{total_epoch} épocas concluídas")


def cleanup_training_artifacts(project_name: str, keep_only_final: bool = True) -> float:
    """Remove temporary resume checkpoints and feature caches after final model export.

    Returns total space freed in MB. Keeps the final exported .pth model, .index,
    config.json, and model_info.json intact.
    """
    name = sanitize_project_name(project_name)
    exp_dir = LOGS_DIR / name
    if not exp_dir.is_dir():
        return 0.0

    # Safety check: only delete resume/temp files if a valid exported inference .pth exists
    inference_pths = sorted(
        (
            p for p in exp_dir.glob("*.pth")
            if not p.name.startswith(("G_", "D_", "f0G", "f0D")) and p.stat().st_size > 1_000_000
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not inference_pths:
        return 0.0

    freed_bytes = 0

    def _rm_path(target: Path) -> None:
        nonlocal freed_bytes
        if not target.exists():
            return
        if target.is_file():
            try:
                freed_bytes += target.stat().st_size
                target.unlink()
            except OSError:
                pass
        elif target.is_dir():
            for sub in target.rglob("*"):
                if sub.is_file():
                    try:
                        freed_bytes += sub.stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(target, ignore_errors=True)

    # Remove G_*.pth and D_*.pth resume checkpoints
    for ckpt in exp_dir.glob("*.pth"):
        if ckpt.name.startswith(("G_", "D_", "f0G", "f0D")):
            _rm_path(ckpt)

    # Optionally remove older intermediate exported .pth weights, keeping only the newest final one
    if keep_only_final and len(inference_pths) > 1:
        for older in inference_pths[1:]:
            _rm_path(older)

    # Remove temporary training directories & filelist
    for subname in (
        "sliced_audios",
        "sliced_audios_16k",
        "extracted",
        "f0",
        "f0_voiced",
        "hsvc_prepared",
        "eval",
        "filelist.txt",
    ):
        _rm_path(exp_dir / subname)

    # Remove intermediate separation/cleanup folders in studio_projects (keep raw/ and dataset/)
    proj_dir = PROJECTS_DIR / name
    if proj_dir.is_dir():
        for subname in ("extracted", "cleaned"):
            sub = proj_dir / subname
            if sub.is_dir():
                for f in sub.iterdir():
                    _rm_path(f)

    return round(freed_bytes / (1024 * 1024), 2)


def run_voice_conversion(
    input_path: Path,
    pth_path: str,
    index_path: str = "",
    pitch: int = 0,
    index_rate: float = 0.75,
    protect: float = 0.33,
    volume_envelope: float = 0.25,
    f0_method: str = "rmvpe",
    cleanup_mode: str = "off",
    cleanup_strength: float = 12.0,
    export_format: str = "MP3",
    embedder_model: str = "contentvec",
) -> dict[str, Any]:
    if not Path(pth_path).is_file():
        raise FileNotFoundError(f"Modelo não encontrado: {pth_path}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(pth_path).stem)
    in_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", input_path.stem)[:32]
    fmt = export_format.upper() if export_format.upper() in ("MP3", "WAV", "FLAC") else "MP3"

    # Ensure browser recordings (e.g., webm/ogg) are cleanly decoded to WAV first
    with tempfile.TemporaryDirectory(prefix="studio-conv-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        wav_in = tmp_path / "source.wav"
        dec = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(input_path),
                "-vn", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
                str(wav_in),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if dec.returncode != 0 or not wav_in.is_file():
            raise RuntimeError(f"Não foi possível decodificar o áudio de entrada: {dec.stderr}")

        tmp_wav_out = tmp_path / "converted.wav"
        cmd = [
            str(APPLIO_PYTHON), "core.py", "infer",
            "--input-path", str(wav_in),
            "--output-path", str(tmp_wav_out),
            "--pth-path", str(pth_path),
            "--pitch", str(int(pitch)),
            "--index-rate", str(float(index_rate)),
            "--protect", str(float(protect)),
            "--volume-envelope", str(float(volume_envelope)),
            "--f0-method", f0_method,
            "--cleanup-mode", cleanup_mode,
            "--cleanup-strength", str(float(cleanup_strength)),
            "--cleanup-stage", "input",
            "--export-format", "WAV",
            "--embedder-model", embedder_model,
        ]
        if index_path and Path(index_path).is_file():
            cmd.extend(["--index-path", str(index_path)])

        res = subprocess.run(
            cmd,
            cwd=str(APPLIO_ROOT),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout)[-1500:]
            raise RuntimeError(f"Erro na conversão de voz: {err}")

        if not tmp_wav_out.is_file():
            raise RuntimeError("A conversão terminou, mas o arquivo WAV temporário não foi gerado.")

        out_stem = f"{ts}_{in_stem}_as_{model_stem}"
        if fmt == "MP3":
            final_file = OUTPUTS_DIR / f"{out_stem}.mp3"
            enc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(tmp_wav_out),
                    "-c:a", "libmp3lame",
                    "-b:a", "320k",
                    "-id3v2_version", "3",
                    str(final_file),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if enc.returncode != 0 or not final_file.is_file():
                raise RuntimeError(f"Erro ao codificar MP3 320 kbps: {enc.stderr}")
        elif fmt == "FLAC":
            final_file = OUTPUTS_DIR / f"{out_stem}.flac"
            enc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(tmp_wav_out),
                    "-c:a", "flac",
                    str(final_file),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if enc.returncode != 0 or not final_file.is_file():
                raise RuntimeError(f"Erro ao codificar FLAC: {enc.stderr}")
        else:
            final_file = OUTPUTS_DIR / f"{out_stem}.wav"
            shutil.copy2(tmp_wav_out, final_file)

        info = ffprobe_info(final_file)
        return {
            "filename": final_file.name,
            "url": f"/api/outputs/{final_file.name}",
            "duration": info["duration"],
            "size_mb": round(info["size"] / (1024 * 1024), 2),
            "log": (res.stdout or "")[-800:],
        }


def get_system_info() -> dict[str, Any]:
    gpu_name = "CPU"
    vram_used_mb = 0
    vram_total_mb = 0
    gpu_util = 0
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            gpu_name = parts[0]
            vram_used_mb = int(float(parts[1]))
            vram_total_mb = int(float(parts[2]))
            gpu_util = int(float(parts[3]))
    except Exception:
        pass

    return {
        "gpu_name": gpu_name,
        "vram_used_mb": vram_used_mb,
        "vram_total_mb": vram_total_mb,
        "gpu_util": gpu_util,
        "separator_ready": SEP_BIN.is_file(),
        "applio_ready": APPLIO_PYTHON.is_file(),
        "vocal_models": {k: v["label"] for k, v in VOCAL_MODELS.items()},
        "dereverb_models": {k: v["label"] for k, v in DEREVERB_MODELS.items()},
    }
