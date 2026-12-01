import asyncio
import base64
import gzip
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Union
from uuid import uuid4
from collections import defaultdict, deque

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from config import settings
from engine import InferenceEngine
from jobs import (
    cleanup_expired_jobs,
    create_job,
    get_job,
    is_cancelled,
    request_cancel,
    store_count,
    update_job,
)
from logger import get_logger
from schemas import (
    ErrorResponse,
    JobResponse,
    JobStatus,
    ModelListItem,
    ModelMethod,
    PredictJsonRequest,
    VersionResponse,
)
from packs import PackError, delete_pack, install_files, install_zip, list_packs
from validation import parse_affine, parse_dimensions, parse_raw_volume, validate_model_id

STATIC_DIR = Path(__file__).resolve().parent / "static"

log = get_logger(__name__)

# --- LIFECYCLE MANAGEMENT ---
engine = InferenceEngine(models_dir=settings.models_dir)
rate_buckets = defaultdict(deque)
_running_jobs = 0
_jobs_lock = asyncio.Lock()
_cleanup_task = None


def _cleanup_rate_buckets():
    now = time.time()
    expired = [
        ip for ip, bucket in rate_buckets.items()
        if not bucket or now - bucket[-1] > settings.rate_limit_window_seconds * 2
    ]
    for ip in expired:
        del rate_buckets[ip]
    return len(expired)


async def _periodic_cleanup():
    while True:
        await asyncio.sleep(300)
        removed = cleanup_expired_jobs(settings.job_ttl_seconds)
        stale = _cleanup_rate_buckets()
        if removed or stale:
            log.info("Cleaned up %d expired jobs, %d stale rate buckets", removed, stale)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cleanup_task
    _cleanup_task = asyncio.create_task(_periodic_cleanup())
    engine.load_all_models()
    log.info("Server started, serving on 0.0.0.0:8000")
    yield
    _cleanup_task.cancel()
    log.info("Server shutting down")

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid4()))
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


def _exempt_from_rate_limit(request: Request) -> bool:
    """Job polling is every 600ms for up to 5 minutes; do not count it against the cap."""
    if request.method in ("OPTIONS",):
        return True
    path = request.url.path.rstrip("/") or "/"
    if request.method == "GET" and (
        path.startswith("/jobs/") or path in ("/health", "/version")
    ):
        return True
    if request.method == "DELETE" and path.startswith("/jobs/"):
        return True
    if request.method == "POST" and path in ("/reload", "/admin/api/packs"):
        return True
    if request.method == "GET" and (path in ("/", "/admin") or path.startswith("/admin/")):
        return True
    if request.method == "DELETE" and path.startswith("/admin/api/packs"):
        return True
    return False


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if _exempt_from_rate_limit(request):
        return await call_next(request)
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = rate_buckets[client_ip]
    window = settings.rate_limit_window_seconds
    while bucket and now - bucket[0] > window:
        bucket.popleft()
    if len(bucket) >= settings.rate_limit_max_requests:
        log.warning("Rate limit exceeded for client %s", client_ip)
        payload = ErrorResponse(
            error="Rate limit exceeded",
            detail="Too many requests, please retry later",
            request_id=str(uuid4()),
        )
        return JSONResponse(status_code=429, content=payload.model_dump())
    bucket.append(now)
    return await call_next(request)


def _error(status_code: int, error: str, detail: str, request: Request) -> JSONResponse:
    payload = ErrorResponse(error=error, detail=detail, request_id=request.state.request_id)
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _require_admin_token(request: Request) -> Optional[JSONResponse]:
    if not settings.reload_token:
        return _error(403, "Admin locked", "Set RELOAD_TOKEN in .env to enable checkpoint writes", request)
    provided = request.headers.get("X-Reload-Token", "")
    if provided != settings.reload_token:
        return _error(401, "Unauthorized", "Invalid or missing X-Reload-Token", request)
    return None


async def _reload_engine(request: Request) -> Union[int, JSONResponse]:
    async with _jobs_lock:
        if _running_jobs > 0:
            return _error(409, "Busy", "Cannot reload while inference jobs are running", request)
        return await asyncio.to_thread(engine.reload)


def _serialize_models() -> list[dict]:
    items = []
    for model_id, meta in engine.metadata_store.items():
        display_name = meta.name or model_id
        description = meta.description or f"{meta.method.value.title()} model using {meta.engine.value}"
        model_item = ModelListItem(
            id=model_id,
            name=display_name,
            description=description,
            goal=meta.goal,
            input_shape=meta.input_shape,
            input_format=meta.input_format or "Raw float32 voxel stream + dimensions [x,y,z]",
            output_classes=meta.output_classes,
            method_id=model_id,
            method_name=display_name,
        )
        items.append(model_item.model_dump())
    return items


def _to_nii_gz_bytes(volume: np.ndarray, affine: Optional[np.ndarray] = None) -> bytes:
    aff = np.eye(4, dtype=np.float64) if affine is None else np.asarray(affine, dtype=np.float64)
    image = nib.Nifti1Image(np.ascontiguousarray(volume.astype(np.uint8, copy=False)), aff)
    raw = image.to_bytes()
    buf = BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def _nifti_response(payload: bytes) -> Response:
    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="segmentation.nii.gz"'},
    )


@dataclass
class PreparedInference:
    model_id: str
    dims: tuple
    data: np.ndarray
    affine: np.ndarray


def _prepare_inference(
    request: Request,
    model_id: str,
    dims: tuple,
    content: bytes,
    geometry: Optional[str],
) -> Union[PreparedInference, JSONResponse]:
    if len(engine.loaded_models) == 0:
        return _error(503, "Model unavailable", "No models are loaded", request)
    if model_id not in engine.loaded_models:
        return _error(404, "Unknown model", f"Model '{model_id}' not found", request)
    try:
        validate_model_id(model_id, engine.loaded_models.keys())
    except KeyError:
        return _error(404, "Unknown model", f"Model '{model_id}' not found", request)

    meta = engine.metadata_store[model_id]
    if meta.method != ModelMethod.SEGMENTATION:
        return _error(422, "Input/model mismatch", "Selected model is not a segmentation model", request)

    if len(content) > settings.max_upload_bytes:
        return _error(413, "Payload too large", "Input file exceeds configured maximum size", request)

    try:
        data = parse_raw_volume(content, dims, settings.max_voxels)
    except ValueError as exc:
        return _error(400, "Invalid payload", str(exc), request)

    return PreparedInference(
        model_id=model_id,
        dims=dims,
        data=data,
        affine=parse_affine(geometry),
    )


async def _prepare_multipart(
    request: Request,
    file: UploadFile,
    dimensions: str,
    model_id: str,
    geometry: Optional[str],
) -> Union[PreparedInference, JSONResponse]:
    try:
        dims = parse_dimensions(dimensions)
    except ValueError as exc:
        return _error(400, "Invalid dimensions", str(exc), request)
    content = await file.read()
    return _prepare_inference(request, model_id, dims, content, geometry)


def _job_payload(record) -> JobResponse:
    completed = record.status == JobStatus.COMPLETED and record.result_bytes is not None
    return JobResponse(
        job_id=record.job_id,
        id=record.job_id,
        status=record.status,
        model_id=record.model_id,
        progress=record.progress,
        created_at=record.created_at,
        started_at=record.started_at,
        completed_at=record.completed_at,
        result_url=f"/jobs/{record.job_id}/result" if completed else None,
        error=record.error,
        detail=record.error,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return _error(400, "Invalid request", str(exc), request)


@app.get("/")
@app.get("/admin")
def admin_page():
    page = STATIC_DIR / "admin.html"
    if not page.is_file():
        return JSONResponse({"error": "Admin UI missing", "detail": str(page)}, status_code=500)
    return FileResponse(page, media_type="text/html")


@app.get("/admin/api/packs")
def admin_list_packs():
    return {
        "models_dir": engine.models_dir,
        "admin_enabled": bool(settings.reload_token),
        "loaded_models": len(engine.loaded_models),
        "packs": list_packs(engine.models_dir, engine.loaded_models.keys()),
    }


@app.post("/admin/api/packs")
async def admin_install_pack(
    request: Request,
    model_id: str = Form(...),
    files: List[UploadFile] = File(...),
):
    denied = _require_admin_token(request)
    if denied:
        return denied
    payloads: list[tuple[str, bytes]] = []
    total = 0
    for upload in files:
        content = await upload.read()
        total += len(content)
        if total > settings.max_upload_bytes:
            return _error(413, "Payload too large", "Upload exceeds configured maximum size", request)
        payloads.append((upload.filename or "upload.bin", content))
    try:
        if len(payloads) == 1 and payloads[0][0].lower().endswith(".zip"):
            installed = install_zip(engine.models_dir, model_id, payloads[0][1], settings.max_upload_bytes)
        else:
            installed = install_files(engine.models_dir, model_id, payloads)
    except PackError as exc:
        return _error(400, "Invalid pack", str(exc), request)

    loaded = await _reload_engine(request)
    if isinstance(loaded, JSONResponse):
        return loaded
    return {"status": "ok", "id": installed, "loaded_models": loaded, "device": engine.device}


@app.delete("/admin/api/packs/{model_id}")
async def admin_delete_pack(model_id: str, request: Request):
    denied = _require_admin_token(request)
    if denied:
        return denied
    try:
        delete_pack(engine.models_dir, model_id)
    except PackError as exc:
        return _error(400, "Invalid pack", str(exc), request)
    except FileNotFoundError:
        return _error(404, "Pack not found", f"Pack '{model_id}' not found", request)

    loaded = await _reload_engine(request)
    if isinstance(loaded, JSONResponse):
        return loaded
    return {"status": "ok", "id": model_id, "loaded_models": loaded}


@app.get("/models")
def list_models():
    """Return available models in frontend-compatible array shape."""
    return _serialize_models()

@app.get("/models/{model_id}")
def get_model(model_id: str, request: Request):
    if model_id not in engine.metadata_store:
        return _error(404, "Unknown model", f"Model '{model_id}' not found", request)
    for item in _serialize_models():
        if str(item["id"]) == model_id:
            return item
    return _error(404, "Unknown model", f"Model '{model_id}' not found", request)


@app.get("/health")
def health():
    loaded = len(engine.metadata_store)
    return {
        "status": "ok",
        "loaded_models": loaded,
        "ready": loaded > 0,
        "device": engine.device,
        "models_dir": engine.models_dir,
    }


@app.get("/version", response_model=VersionResponse)
def version():
    return VersionResponse(version=settings.backend_version, model_pack_version=settings.model_pack_version)


@app.post("/reload")
async def reload_models(request: Request):
    """Rescan MODELS_DIR. Disabled unless RELOAD_TOKEN is set. Use after dropping checkpoints."""
    denied = _require_admin_token(request)
    if denied:
        if denied.status_code == 403:
            return _error(404, "Not found", "Reload is disabled (set RELOAD_TOKEN to enable)", request)
        return denied

    loaded = await _reload_engine(request)
    if isinstance(loaded, JSONResponse):
        return loaded
    return {
        "status": "ok",
        "loaded_models": loaded,
        "device": engine.device,
        "models_dir": engine.models_dir,
    }


@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    dimensions: str = Form(...),
    model_id: str = Form(...),
    geometry: Optional[str] = Form(None),
):
    prepared = await _prepare_multipart(request, file, dimensions, model_id, geometry)
    if isinstance(prepared, JSONResponse):
        return prepared

    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(engine.run_inference, prepared.model_id, prepared.data),
            timeout=settings.inference_timeout_seconds,
        )
    except asyncio.TimeoutError:
        return _error(503, "Model unavailable", "Inference timed out", request)
    except Exception as exc:
        return _error(500, "Inference failed", str(exc), request)

    if tuple(result.shape) != tuple(prepared.dims):
        return _error(
            422,
            "Input/model mismatch",
            f"Expected output dimensions {list(prepared.dims)}, got {list(result.shape)}",
            request,
        )

    return _nifti_response(_to_nii_gz_bytes(result, prepared.affine))


@app.post("/predict/{model_id}")
async def predict_legacy(model_id: str, file: UploadFile = File(...)):
    """
    Legacy endpoint retained for compatibility.
    This path accepts a raw voxel upload only for fallback clients.
    """
    _ = model_id
    _ = await file.read()
    payload = ErrorResponse(
        error="Invalid request",
        detail="Use POST /predict with multipart fields: file, dimensions, model_id",
        request_id=str(uuid4()),
    )
    return JSONResponse(
        status_code=400,
        content=payload.model_dump(),
    )

async def _run_job_in_background(
    job_id: str, model_id: str, data: np.ndarray, dims: tuple, affine: np.ndarray
):
    global _running_jobs
    try:
        if is_cancelled(job_id):
            return
        update_job(job_id, status=JobStatus.RUNNING, started_at=time.time(), progress=10)
        result = await asyncio.wait_for(
            asyncio.to_thread(engine.run_inference, model_id, data),
            timeout=settings.inference_timeout_seconds,
        )
        if is_cancelled(job_id):
            return
        if tuple(result.shape) != tuple(dims):
            update_job(
                job_id,
                status=JobStatus.FAILED,
                completed_at=time.time(),
                progress=0,
                error=f"Expected output dimensions {list(dims)}, got {list(result.shape)}",
            )
            return

        update_job(job_id, progress=90)
        nifti_bytes = _to_nii_gz_bytes(result, affine)
        if is_cancelled(job_id):
            return
        update_job(
            job_id,
            status=JobStatus.COMPLETED,
            completed_at=time.time(),
            progress=100,
            result_bytes=nifti_bytes,
        )
    except asyncio.TimeoutError:
        update_job(
            job_id,
            status=JobStatus.FAILED,
            completed_at=time.time(),
            progress=0,
            error="Inference timed out",
        )
    except Exception as exc:
        update_job(
            job_id,
            status=JobStatus.FAILED,
            completed_at=time.time(),
            progress=0,
            error=str(exc),
        )
    finally:
        async with _jobs_lock:
            _running_jobs -= 1


def _decode_and_validate(body, request) -> Union[PreparedInference, JSONResponse]:
    """Shared validation for JSON endpoints."""
    try:
        dims = parse_dimensions(json.dumps(body.dimensions))
    except ValueError as exc:
        return _error(400, "Invalid dimensions", str(exc), request)

    try:
        content = base64.b64decode(body.file_base64, validate=True)
    except Exception as exc:
        return _error(400, "Invalid base64 payload", str(exc), request)

    return _prepare_inference(request, body.model_id, dims, content, None)


@app.post("/predict-json")
async def predict_json(
    request: Request,
    body: PredictJsonRequest,
):
    """JSON-based inference endpoint — returns NIfTI bytes synchronously."""
    prepared = _decode_and_validate(body, request)
    if isinstance(prepared, JSONResponse):
        return prepared

    try:
        inference_result = await asyncio.wait_for(
            asyncio.to_thread(engine.run_inference, prepared.model_id, prepared.data),
            timeout=settings.inference_timeout_seconds,
        )
    except asyncio.TimeoutError:
        return _error(503, "Model unavailable", "Inference timed out", request)
    except Exception as exc:
        return _error(500, "Inference failed", str(exc), request)

    if tuple(inference_result.shape) != tuple(prepared.dims):
        return _error(
            422,
            "Input/model mismatch",
            f"Expected output dimensions {list(prepared.dims)}, got {list(inference_result.shape)}",
            request,
        )

    return _nifti_response(_to_nii_gz_bytes(inference_result, prepared.affine))


@app.post("/jobs")
async def submit_job(
    request: Request,
    file: UploadFile = File(...),
    dimensions: str = Form(...),
    model_id: str = Form(...),
    geometry: Optional[str] = Form(None),
):
    """Submit inference as a background job — same multipart body as POST /predict."""
    global _running_jobs

    prepared = await _prepare_multipart(request, file, dimensions, model_id, geometry)
    if isinstance(prepared, JSONResponse):
        return prepared

    async with _jobs_lock:
        if _running_jobs >= settings.max_concurrent_jobs:
            return _error(503, "Too many jobs", "Maximum concurrent jobs reached", request)
        _running_jobs += 1

    record = create_job(prepared.model_id)
    asyncio.create_task(
        _run_job_in_background(
            record.job_id,
            prepared.model_id,
            prepared.data,
            prepared.dims,
            prepared.affine,
        )
    )

    return _job_payload(record)


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str, request: Request):
    """Poll a job for status. Completed jobs include result_url for NIfTI bytes."""
    record = get_job(job_id)
    if record is None:
        return _error(404, "Job not found", f"Job '{job_id}' not found", request)

    if store_count() > 100:
        cleanup_expired_jobs(settings.job_ttl_seconds)

    return _job_payload(record)


@app.get("/jobs/{job_id}/result")
async def get_job_result(job_id: str, request: Request):
    """Return segmentation NIfTI bytes for a completed job."""
    record = get_job(job_id)
    if record is None:
        return _error(404, "Job not found", f"Job '{job_id}' not found", request)
    if record.status == JobStatus.CANCELLED:
        return _error(409, "Job cancelled", "Job was cancelled before a result was produced", request)
    if record.status == JobStatus.FAILED:
        return _error(500, "Inference failed", record.error or "Job failed", request)
    if record.status != JobStatus.COMPLETED or record.result_bytes is None:
        return _error(409, "Job not ready", f"Job status is '{record.status.value}'", request)
    return _nifti_response(record.result_bytes)


@app.delete("/jobs/{job_id}")
async def cancel_job(job_id: str, request: Request):
    """Cancel a queued/running job. No-op if already terminal."""
    record = request_cancel(job_id)
    if record is None:
        return _error(404, "Job not found", f"Job '{job_id}' not found", request)
    return _job_payload(record)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        timeout_keep_alive=settings.inference_timeout_seconds + 10,
    )
