"""FastAPI server for Applio Voice Studio on port 7860."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from studio.pipeline import (
    LOGS_DIR,
    OUTPUTS_DIR,
    StudioJobManager,
    delete_trained_model,
    discover_trained_models,
    ensure_project_dirs,
    export_model_zip,
    get_system_info,
    import_model_files,
    list_all_projects,
    list_converted_outputs,
    list_project_files,
    run_voice_conversion,
    safe_filename,
    sanitize_project_name,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Applio Voice Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

job_manager = StudioJobManager()


class StartJobRequest(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=64)
    mode: str = Field("full", pattern="^(prepare|train|full)$")
    vocal_model: str = "mel_roformer"
    dereverb_model: str = "off"
    denoise_mode: str = "deepfilter"
    denoise_strength: float = Field(14.0, ge=1.0, le=30.0)
    highpass_hz: int = Field(75, ge=0, le=200)
    target_lufs: float = Field(-16.0, ge=-28.0, le=-8.0)
    trim_silence: bool = True
    architecture: str = Field("RVC", pattern="^(RVC|HSVC)$")
    vocoder: str = "HiFi-GAN"
    sample_rate: int = 48000
    f0_method: str = "rmvpe"
    embedder_model: str = "contentvec"
    total_epoch: int = Field(250, ge=5, le=2000)
    save_every_epoch: int = Field(25, ge=1, le=100)
    save_only_final: bool = True
    batch_size: int = Field(8, ge=1, le=32)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    return get_system_info()


@app.get("/api/projects")
def api_projects() -> dict[str, Any]:
    return {"projects": list_all_projects()}


@app.get("/api/projects/{project_name}")
def api_project_detail(project_name: str) -> dict[str, Any]:
    try:
        return list_project_files(project_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projects/{project_name}/upload")
async def api_upload_files(
    project_name: str,
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    try:
        dirs = ensure_project_dirs(project_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = []
    for upload in files:
        try:
            fname = safe_filename(upload.filename or "audio.wav")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        dest = dirs["raw"] / fname
        # Avoid overwriting identically named files by adding numeric suffix if needed
        counter = 1
        while dest.exists():
            dest = dirs["raw"] / f"{Path(fname).stem}_{counter}{Path(fname).suffix}"
            counter += 1

        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        await upload.close()
        saved.append(dest.name)

    return {
        "uploaded": saved,
        "project": list_project_files(project_name),
    }


@app.delete("/api/projects/{project_name}/files/{stage}/{filename}")
def api_delete_file(project_name: str, stage: str, filename: str) -> dict[str, Any]:
    if stage not in ("raw", "dataset"):
        raise HTTPException(status_code=400, detail="Stage inválido.")
    try:
        dirs = ensure_project_dirs(project_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    target = dirs[stage] / Path(filename).name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Arquivo não encontrado.")
    target.unlink()
    return {"deleted": target.name, "project": list_project_files(project_name)}


@app.get("/api/projects/{project_name}/audio/{stage}/{filename}")
def api_stream_project_audio(project_name: str, stage: str, filename: str) -> FileResponse:
    if stage not in ("raw", "extracted", "cleaned", "dataset"):
        raise HTTPException(status_code=400, detail="Stage inválido.")
    try:
        dirs = ensure_project_dirs(project_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    target = dirs[stage] / Path(filename).name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Áudio não encontrado.")
    return FileResponse(str(target), filename=target.name)


@app.post("/api/jobs/start")
def api_start_job(req: StartJobRequest) -> dict[str, Any]:
    try:
        return job_manager.start_job(
            project_name=req.project_name,
            mode=req.mode,
            options=req.model_dump(),
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/stop")
def api_stop_job() -> dict[str, Any]:
    stopped = job_manager.stop()
    return {"stopped": stopped, "job": job_manager.get_status()}


@app.get("/api/jobs/current")
def api_current_job() -> dict[str, Any]:
    return {"job": job_manager.get_status()}


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {
        "models": discover_trained_models(),
        "outputs": list_converted_outputs(),
    }


@app.get("/api/models/download")
def api_download_model(path: str) -> FileResponse:
    target = Path(path).resolve()
    logs_root = LOGS_DIR.resolve()
    if logs_root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Arquivo de modelo não encontrado.")
    return FileResponse(str(target), filename=target.name)


@app.get("/api/models/export")
def api_export_model(path: str, background_tasks: BackgroundTasks) -> FileResponse:
    try:
        zip_path, download_name = export_model_zip(path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Falha ao exportar modelo: {exc}") from exc

    background_tasks.add_task(lambda p: Path(p).unlink(missing_ok=True), str(zip_path))
    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        filename=download_name,
    )


@app.post("/api/models/import")
async def api_import_model(
    files: list[UploadFile] = File(...),
    model_name: str = Form(""),
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="studio-import-up-") as tmp_dir:
        saved_paths: list[Path] = []
        for upload in files:
            orig_name = Path(upload.filename or "model.zip").name
            dest = Path(tmp_dir) / orig_name
            with dest.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            await upload.close()
            saved_paths.append(dest)

        try:
            imported = import_model_files(saved_paths, model_name=model_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Erro ao importar modelo: {exc}") from exc

    return {
        "imported": imported,
        "models": discover_trained_models(),
    }


@app.delete("/api/models")
def api_delete_model(path: str) -> dict[str, Any]:
    try:
        res = delete_trained_model(path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {**res, "models": discover_trained_models()}


@app.post("/api/convert")
async def api_convert_voice(
    audio: UploadFile = File(...),
    pth_path: str = Form(...),
    index_path: str = Form(""),
    pitch: int = Form(0),
    index_rate: float = Form(0.75),
    protect: float = Form(0.33),
    volume_envelope: float = Form(0.25),
    f0_method: str = Form("rmvpe"),
    cleanup_mode: str = Form("off"),
    cleanup_strength: float = Form(12.0),
    export_format: str = Form("MP3"),
    embedder_model: str = Form("contentvec"),
) -> dict[str, Any]:
    if job_manager.is_running():
        raise HTTPException(
            status_code=409,
            detail="Há um preparo ou treinamento rodando na GPU no momento. Aguarde concluir ou pare antes de converter.",
        )

    suffix = Path(audio.filename or "gravacao.webm").suffix.lower() or ".wav"
    with tempfile.TemporaryDirectory(prefix="studio-in-") as tmp_dir:
        tmp_in = Path(tmp_dir) / f"input{suffix}"
        with tmp_in.open("wb") as out:
            shutil.copyfileobj(audio.file, out)
        await audio.close()

        try:
            result = run_voice_conversion(
                input_path=tmp_in,
                pth_path=pth_path,
                index_path=index_path,
                pitch=pitch,
                index_rate=index_rate,
                protect=protect,
                volume_envelope=volume_envelope,
                f0_method=f0_method,
                cleanup_mode=cleanup_mode,
                cleanup_strength=cleanup_strength,
                export_format=export_format,
                embedder_model=embedder_model,
            )
            return result
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/outputs/{filename}")
def api_output_file(filename: str) -> FileResponse:
    target = OUTPUTS_DIR / Path(filename).name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Áudio de saída não encontrado.")
    return FileResponse(str(target), filename=target.name)


@app.delete("/api/outputs/{filename}")
def api_delete_output(filename: str) -> dict[str, Any]:
    target = OUTPUTS_DIR / Path(filename).name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Áudio não encontrado.")
    target.unlink()
    return {"deleted": target.name}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("studio.server:app", host="0.0.0.0", port=7860, reload=False)
