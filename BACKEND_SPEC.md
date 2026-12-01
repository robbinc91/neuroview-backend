# NeuroScan AI Backend Specification

This document defines the HTTP contract the NeuroScan AI desktop app uses for external/cloud segmentation inference.

It is written so a separate backend (including `.relations/neuroview-backend`) stays compatible with current frontend behavior in `utils/inferenceJob.ts` and `components/ProcessingPanel.tsx`.

## 1) Scope

The app performs viewing, processing, and local threshold segmentation on the client.

The backend is required only for:

- Discovering available segmentation methods/models from a URL the user enters.
- Running remote inference on the loaded volume and returning a segmentation volume.

Reporting (Gemini) does **not** go through this API.

## 2) Current Frontend Contract

The Segmentation panel (External / Cloud Inference) uses:

- Base URL entered by the user (example: `http://localhost:8000`; trailing slash is stripped)
- `GET {baseUrl}/models` — load methods (debounced ~600 ms when the URL changes)
- **Preferred:** `POST {baseUrl}/jobs` → poll `GET {baseUrl}/jobs/{id}` → `GET` result bytes
- **Fallback:** `POST {baseUrl}/predict` if `/jobs` returns HTTP 404 or 405, or the create response has no job id
- **Cancel:** `DELETE {baseUrl}/jobs/{id}` (best-effort; ignored if the endpoint is missing)

Client wait: **5 minutes** (`timeoutMs` default). Job poll interval: **600 ms**.

### 2.1 `GET /models`

Used to populate the method dropdown before inference.

#### Accepted response shape

Response must be a JSON **array**. Each item may include:

- `id` (string or number) OR `method_id`
- `name` OR `method_name`
- `description` (string recommended)
- `goal` (optional string)
- `input_shape` (optional string or number array)
- `input_format` (optional string, recommended)
- `output_classes` (optional string array)

The app normalizes aliases (`method_id`, `method_name`) but standard names are preferred. An empty array is treated as “connected, but no methods were found.” A non-array body is a connection failure.

#### Recommended response example

```json
[
  {
    "id": "unet_brain_v1",
    "name": "UNet Brain Mask",
    "description": "Whole-brain segmentation for T1 MRI volumes.",
    "goal": "Extract intracranial mask",
    "input_format": "Raw float32 voxel stream + dimensions [x,y,z]",
    "input_shape": [256, 256, 160],
    "output_classes": ["0:background", "1:brain"]
  },
  {
    "id": "tumor_multiclass_v2",
    "name": "Tumor Multiclass",
    "description": "Multi-class glioma segmentation.",
    "goal": "Segment edema, non-enhancing core, enhancing tumor",
    "input_format": "Raw float32 voxel stream + dimensions [x,y,z]",
    "output_classes": ["0:bg", "1:edema", "2:core", "3:enhancing"]
  }
]
```

### 2.2 Shared multipart body (`POST /jobs` and `POST /predict`)

#### Request type

- `multipart/form-data`

#### Form fields the app always sends

- `file`: binary blob named `volume.raw`, `Content-Type: application/octet-stream`
- `dimensions`: JSON stringified array, e.g. `"[256,256,160]"`
- `model_id`: selected model ID from `/models`
- `geometry`: JSON string describing patient-space placement of the voxel grid (see below)

#### Voxel payload

The client copies the loaded volume to a **`Float32Array`** (little-endian) before upload. Length must equal `x * y * z`. Layout is the app’s voxel order: `i` fastest, then `j`, then `k` (same as `nifti-reader-js` image data).

Backends should still accept `int16` / `uint16` of matching byte length for older clients, then convert to `float32` internally.

#### `geometry` JSON shape

```json
{
  "dimensions": [256, 256, 160],
  "affine_row_major": [m0, ..., m15],
  "space": "LPS | RAS | SCANNER_ANAT | MNI_152 | UNKNOWN",
  "notes": "optional free-text provenance"
}
```

- `affine_row_major` is a **4×4 row-major** matrix mapping **voxel index column** \([i, j, k, 1]^T\) (i = fastest dimension) to homogeneous patient/world mm, consistent with NIfTI sform/qform as used by `nifti-reader-js`. Voxel **centers** in the client use \((i+0.5, j+0.5, k+0.5)\) when resampling or comparing volumes.
- The field may be JSON `null` when the loaded volume has no affine. `space` defaults to `"UNKNOWN"`; `notes` may be `null`.
- For DICOM-derived volumes, `space` is **`LPS`**. NIfTI files use the reader’s qform/sform codes to set `space` heuristically (`MNI_152`, `SCANNER_ANAT`, `RAS`, or `UNKNOWN`).

Backends that ignore `geometry` still receive `dimensions` + the raw buffer. When `affine_row_major` is a 16-float array it **should** be written into the returned NIfTI header (identity otherwise). For neuroscience-grade inference, backends **should** also use that affine to interpret left/right, mm spacing, and oblique slices, and may resample internally to the model’s canonical grid — then resample labels back to the **input dimensions** before responding.

If the returned volume’s dimensions match the input, the app copies the loaded scan’s affine onto the mask after parse.

#### NIfTI response (jobs result and `/predict`)

- Raw HTTP body as **NIfTI file bytes** (`.nii` or `.nii.gz`) parseable by `nifti-reader-js`.
- Dimensions **must** match the input `dimensions`.
- Datatype should be `uint8` labels (`0` = background). If not `uint8`, the app coerces values to `uint8`.

Recommended success headers:

- `Content-Type: application/octet-stream`
- `Content-Disposition: attachment; filename="segmentation.nii.gz"`

### 2.3 Preferred path: async jobs

Implemented by the desktop app first. Only falls back to `POST /predict` on HTTP **404** or **405** (or a create JSON body with neither `job_id` nor `id`).

#### `POST /jobs`

Same multipart fields as §2.2.

**200** JSON (aliases allowed; the client reads `job_id` or `id`):

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "progress": 0,
  "model_id": "unet_brain_v1",
  "result_url": null,
  "error": null,
  "detail": null
}
```

`progress` is 0–100 and is shown in the UI while polling.

#### `GET /jobs/{id}`

Poll every **600 ms** for up to **5 minutes**.

Accepted `status` values (case-insensitive):

| Status | Client behavior |
| --- | --- |
| `queued`, `running` (or anything else non-terminal) | Keep polling; use `progress` if finite |
| `completed`, `complete`, `success` | Fetch NIfTI from `result_url` if present (absolute or path relative to the base URL); otherwise `GET {baseUrl}/jobs/{id}/result` |
| `failed`, `error` | Fail using `error` or `detail` |
| `cancelled`, `canceled` | Treat as user cancel |

Job **poll** requests must not be counted against a tight per-IP rate limit (a 600 ms poll for 5 minutes is ~500 GETs). Submit (`POST /jobs`) and `/predict` may still be limited.

#### `GET /jobs/{id}/result`

NIfTI bytes as in §2.2 when status is completed.

Recommended errors:

- `404` unknown job
- `409` job not finished, or cancelled before a result existed
- `500` job failed (optional; the client usually already failed on poll `status`)

#### `DELETE /jobs/{id}`

Cancel a queued/running job. The client fires this on user cancel (and does not wait). Terminal jobs may no-op and still return 200 with the current payload.

### 2.4 Fallback: `POST /predict`

Synchronous inference. Same multipart body as §2.2; response is NIfTI bytes (not JSON).

Used when `/jobs` is absent. Progress in the UI is upload/download percentage from `Content-Length` when present.

## 3) Recommended Additional Endpoints

Not required by the current app, but useful for operations:

- `GET /health` → liveness/readiness (example: `{ "status": "ok", "loaded_models": N }`)
- `GET /version` → backend version + model pack version
- `GET /models/{id}` → richer schema for one method
- `POST /predict-json` → JSON body with base64 voxels for non-multipart clients

## 4) Error Handling Contract

### For `GET /models`

- Non-2xx is treated as connection failure.
- The UI surfaces `Server returned {status}` or the fetch error message.

### For `POST /jobs` and `POST /predict`

Use clear HTTP status codes:

- `400` invalid request (missing fields, invalid dimensions, payload size/dtype mismatch)
- `404` unknown model ID (or unknown job on job routes)
- `409` job not ready / cancelled (result route)
- `413` payload too large
- `422` input volume/model mismatch (including non-segmentation models, or output shape ≠ input `dimensions`)
- `429` rate limit
- `500` internal inference failure
- `503` model unavailable, cold start, timeout, or too many concurrent jobs

Recommended JSON error payload:

```json
{
  "error": "Invalid dimensions",
  "detail": "Expected dimensions as JSON array [x,y,z]",
  "request_id": "optional-id"
}
```

The job poll path prefers `error` / `detail` on the **job JSON** after `status` is `failed`. `/predict` errors are shown as `POST /predict returned {status}: {statusText}` unless you need richer UI later.

## 5) CORS and Desktop Behavior

The Electron renderer calls the backend via `fetch`, so CORS still matters in dev (Vite at `http://localhost:5173`) and in some packaged setups.

Recommended CORS policy:

- Allow origins used by app development and packaged runtime (`*` is acceptable for a local research server).
- Allow methods: `GET, POST, DELETE, OPTIONS`
- Allow headers: `Content-Type` (and `*` if you send `X-Request-ID`)
- Allow credentials only if needed (`false` if origins are `*`)

## 6) Performance Targets

Minimum practical targets for good UX:

- `/models`: < 500 ms typical
- Job create: return quickly (`queued`); do not block the HTTP handler on GPU inference
- Total inference: ideally < 10–20 s for common study sizes; client timeout is **300 s**
- Handle 3D volumes up to at least `512 x 512 x 300` with graceful `413` / voxel-count limits

Recommended backend strategies:

- Background job worker (in-process is fine; Redis/Celery optional)
- Warm model cache
- Optional GPU scheduling
- Max request size limits and memory guards
- Exempt `GET /jobs/{id}` (and health/version) from aggressive rate limits

## 7) Security Requirements

- Validate `model_id` against an allow-list of loaded models.
- Validate dimensions and byte length consistency before allocating.
- Reject malformed binary payloads early.
- Add per-IP or per-token rate limiting (not on job polls).
- Add request timeout and inference timeout (align with the client’s 300 s).
- Log requests with request IDs (without storing PHI unless explicitly required).

The voxel buffer is **not** de-identified. Treat the endpoint as a clinical-data processor.

## 8) Data/Model Semantics

Frontend segmentation expectations:

- Label `0` = background
- Positive labels = classes/regions
- Multi-class labels supported (e.g. 1, 2, 3, …)

Returned segmentation should preserve integer labels. Classification-only models should not be offered as runnable methods (or should `422` if selected).

## 9) Backend Tech Recommendations

A practical implementation stack (as in `neuroview-backend`):

- Python + FastAPI (API layer)
- PyTorch / TensorFlow or MONAI (model inference)
- nibabel (NIfTI write, gzip)
- Uvicorn (serving)

## 10) Reference OpenAPI Draft

```yaml
openapi: 3.0.3
info:
  title: NeuroScan Inference API
  version: 1.1.0
paths:
  /models:
    get:
      summary: List available inference methods
      responses:
        '200':
          description: JSON array of model objects
  /jobs:
    post:
      summary: Submit segmentation as a background job
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              type: object
              required: [file, dimensions, model_id]
              properties:
                file:
                  type: string
                  format: binary
                dimensions:
                  type: string
                  example: "[256,256,160]"
                model_id:
                  type: string
                geometry:
                  type: string
      responses:
        '200':
          description: Job accepted (`job_id` / `id`, `status`, `progress`)
  /jobs/{id}:
    get:
      summary: Poll job status
      responses:
        '200':
          description: Job payload; completed jobs include `result_url`
        '404':
          description: Unknown job
    delete:
      summary: Cancel a queued or running job
      responses:
        '200':
          description: Job payload after cancel request
  /jobs/{id}/result:
    get:
      summary: Segmentation NIfTI bytes for a completed job
      responses:
        '200':
          description: NIfTI bytes
          content:
            application/octet-stream: {}
  /predict:
    post:
      summary: Synchronous segmentation (legacy / fallback)
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              type: object
              required: [file, dimensions, model_id]
              properties:
                file:
                  type: string
                  format: binary
                dimensions:
                  type: string
                model_id:
                  type: string
                geometry:
                  type: string
      responses:
        '200':
          description: Segmentation NIfTI bytes
          content:
            application/octet-stream: {}
```

## 11) Compatibility Checklist

Before connecting a backend to the app, verify:

- [ ] `GET /models` returns a non-empty JSON array
- [ ] each model has at least `id` + `name` + `description`
- [ ] the UI can show `input_format` or `input_shape`
- [ ] `POST /jobs` accepts `file`, `dimensions`, `model_id`, `geometry` and returns `job_id` or `id`
- [ ] `GET /jobs/{id}` reports `completed` (or `complete` / `success`) and a usable `result_url` or `/result` path
- [ ] `GET` of the result body is valid NIfTI (`.nii` or `.nii.gz`)
- [ ] response dimensions equal input dimensions
- [ ] labels are integer-like and usable as segmentation classes
- [ ] `DELETE /jobs/{id}` is harmless if unimplemented (client ignores failures)
- [ ] `POST /predict` still works as a 404/405 fallback with the same multipart fields
- [ ] job polling does not hit `429` under a 600 ms poll for several minutes

## 12) Suggested Future Enhancements

Not required by the current app:

- Return confidence maps as an optional second output
- Support multi-modal inputs (T1/T2/FLAIR) with channel metadata
- Model-specific validation rules in `/models/{id}` (canonical grid, modality)
- Resample to the model grid using `geometry.affine_row_major`, then resample labels back to the input grid
