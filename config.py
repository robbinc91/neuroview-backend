import os
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Settings:
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(512 * 1024 * 1024)))
    max_voxels: int = int(os.getenv("MAX_VOXELS", str(512 * 512 * 300)))
    # Match the desktop app's 5-minute inference wait (BACKEND_SPEC / inferenceJob.ts).
    inference_timeout_seconds: int = int(os.getenv("INFERENCE_TIMEOUT_SECONDS", "300"))
    allowed_origins_raw: str = os.getenv("ALLOWED_ORIGINS", "*")
    backend_version: str = os.getenv("BACKEND_VERSION", "1.0.0")
    model_pack_version: str = os.getenv("MODEL_PACK_VERSION", "dev")
    job_ttl_seconds: int = int(os.getenv("JOB_TTL_SECONDS", "3600"))
    max_concurrent_jobs: int = int(os.getenv("MAX_CONCURRENT_JOBS", "10"))
    rate_limit_window_seconds: int = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
    rate_limit_max_requests: int = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "120"))
    models_dir: str = os.getenv("MODELS_DIR", "models")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    # Empty disables POST /reload. Set in production so you can drop checkpoints without a rebuild.
    reload_token: str = os.getenv("RELOAD_TOKEN", "")

    @property
    def allowed_origins(self) -> List[str]:
        raw = self.allowed_origins_raw.strip()
        if not raw:
            return ["*"]
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


settings = Settings()
