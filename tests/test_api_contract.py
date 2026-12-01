import base64
import gzip
import io
import json
import threading
import time

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from jobs import clear_jobs
from main import app, engine
from schemas import ModelEngine, ModelMetadata, ModelMethod


def _seed_segmentation_model():
    model_id = "test_seg_model"
    engine.loaded_models = {model_id: object()}
    engine.metadata_store = {
        model_id: ModelMetadata(
            id=model_id,
            checkpoint_name="mock.pt",
            method=ModelMethod.SEGMENTATION,
            engine=ModelEngine.TORCH,
            name="Test Seg Model",
            description="Test segmentation model",
            output_classes=["0:bg", "1:fg"],
        )
    }
    return model_id


def test_models_returns_array_shape():
    _seed_segmentation_model()
    client = TestClient(app)

    response = client.get("/models")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert len(body) == 1
    assert body[0]["id"] == "test_seg_model"
    assert "name" in body[0]
    assert "description" in body[0]


def test_predict_accepts_raw_and_returns_nifti():
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    dims = [8, 8, 4]
    volume = np.zeros(dims, dtype=np.float32)
    volume[1:3, 1:3, 1:2] = 1.0
    payload = volume.tobytes()

    def _fake_run_inference(_model_id, input_data):
        assert _model_id == model_id
        assert tuple(input_data.shape) == tuple(dims)
        return (input_data > 0.5).astype(np.uint8)

    engine.run_inference = _fake_run_inference

    response = client.post(
        "/predict",
        files={"file": ("volume.raw", payload, "application/octet-stream")},
        data={"dimensions": json.dumps(dims), "model_id": model_id},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/octet-stream")
    out_bytes = response.content

    with io.BytesIO(out_bytes) as bio:
        with gzip.GzipFile(fileobj=bio) as gz:
            nii_bytes = gz.read()
    img = nib.Nifti1Image.from_bytes(nii_bytes)
    assert tuple(img.shape) == tuple(dims)


def test_predict_rejects_bad_dimensions():
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    payload = (np.zeros((4, 4, 4), dtype=np.float32)).tobytes()
    response = client.post(
        "/predict",
        files={"file": ("volume.raw", payload, "application/octet-stream")},
        data={"dimensions": "[4,4]", "model_id": model_id},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "Invalid dimensions"


# ---- predict-json tests ----

def _make_b64_volume(dims):
    volume = np.zeros(dims, dtype=np.float32)
    volume[1:3, 1:3, 1:2] = 1.0
    return base64.b64encode(volume.tobytes()).decode("ascii")


def test_predict_json_returns_nifti():
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    dims = [8, 8, 4]

    def _fake(_mid, input_data):
        return (input_data > 0.5).astype(np.uint8)

    engine.run_inference = _fake

    response = client.post(
        "/predict-json",
        json={
            "file_base64": _make_b64_volume(dims),
            "dimensions": dims,
            "model_id": model_id,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/octet-stream")
    out_bytes = response.content
    with io.BytesIO(out_bytes) as bio:
        with gzip.GzipFile(fileobj=bio) as gz:
            nii_bytes = gz.read()
    img = nib.Nifti1Image.from_bytes(nii_bytes)
    assert tuple(img.shape) == tuple(dims)


def test_predict_json_rejects_bad_base64():
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    response = client.post(
        "/predict-json",
        json={
            "file_base64": "not-valid-base64!!",
            "dimensions": [8, 8, 4],
            "model_id": model_id,
        },
    )
    assert response.status_code == 400


def test_predict_json_rejects_bad_dimensions():
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    response = client.post(
        "/predict-json",
        json={
            "file_base64": _make_b64_volume([8, 8, 4]),
            "dimensions": [8, 8],
            "model_id": model_id,
        },
    )
    assert response.status_code == 400


def test_predict_json_rejects_unknown_model():
    client = TestClient(app)

    response = client.post(
        "/predict-json",
        json={
            "file_base64": _make_b64_volume([8, 8, 4]),
            "dimensions": [8, 8, 4],
            "model_id": "nonexistent",
        },
    )
    assert response.status_code == 404


# ---- jobs API tests (NeuroScan multipart contract) ----

_IDENTITY_AFFINE = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
]


def _raw_volume(dims):
    volume = np.zeros(dims, dtype=np.float32)
    volume[1:3, 1:3, 1:2] = 1.0
    return volume.tobytes()


def _geometry(dims, affine=None):
    return json.dumps({
        "dimensions": dims,
        "affine_row_major": affine if affine is not None else _IDENTITY_AFFINE,
        "space": "RAS",
        "notes": "test",
    })


def _post_job(client, model_id, dims=(8, 8, 4), geometry=None):
    data = {
        "dimensions": json.dumps(list(dims)),
        "model_id": model_id,
    }
    if geometry is not None:
        data["geometry"] = geometry
    return client.post(
        "/jobs",
        files={"file": ("volume.raw", _raw_volume(dims), "application/octet-stream")},
        data=data,
    )


def _wait_job(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = client.get(f"/jobs/{job_id}")
        status = last.json().get("status")
        if status in ("completed", "failed", "cancelled"):
            return last
        time.sleep(0.05)
    return last


def test_submit_job_returns_job_id():
    clear_jobs()
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    def _fake(_mid, input_data):
        return (input_data > 0.5).astype(np.uint8)

    engine.run_inference = _fake

    response = _post_job(client, model_id)
    assert response.status_code == 200
    body = response.json()
    assert "job_id" in body
    assert body["id"] == body["job_id"]
    assert body["status"] in ("queued", "running")
    assert body["model_id"] == model_id
    assert "progress" in body


def test_submit_job_rejects_unknown_model():
    clear_jobs()
    client = TestClient(app)

    response = _post_job(client, "nonexistent")
    assert response.status_code == 404


def test_get_job_completed_returns_result_url_and_nifti():
    clear_jobs()
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    def _fake(_mid, input_data):
        return (input_data > 0.5).astype(np.uint8)

    engine.run_inference = _fake

    response = _post_job(client, model_id)
    job_id = response.json()["job_id"]
    poll = _wait_job(client, job_id)
    body = poll.json()
    assert body["status"] == "completed"
    assert body["progress"] == 100
    assert body["result_url"] == f"/jobs/{job_id}/result"

    result = client.get(body["result_url"])
    assert result.status_code == 200
    assert result.headers["content-type"].startswith("application/octet-stream")
    with io.BytesIO(result.content) as bio:
        with gzip.GzipFile(fileobj=bio) as gz:
            nii_bytes = gz.read()
    img = nib.Nifti1Image.from_bytes(nii_bytes)
    assert tuple(img.shape) == (8, 8, 4)


def test_job_result_default_path_without_result_url():
    """App falls back to GET /jobs/{id}/result when result_url is omitted."""
    clear_jobs()
    model_id = _seed_segmentation_model()
    client = TestClient(app)
    engine.run_inference = lambda _mid, data: (data > 0.5).astype(np.uint8)

    job_id = _post_job(client, model_id).json()["job_id"]
    _wait_job(client, job_id)
    result = client.get(f"/jobs/{job_id}/result")
    assert result.status_code == 200
    assert len(result.content) > 0


def test_jobs_accept_geometry_and_bake_affine():
    clear_jobs()
    model_id = _seed_segmentation_model()
    client = TestClient(app)
    engine.run_inference = lambda _mid, data: (data > 0.5).astype(np.uint8)

    affine = [
        2, 0, 0, 10,
        0, 2, 0, 20,
        0, 0, 3, 30,
        0, 0, 0, 1,
    ]
    dims = (8, 8, 4)
    job_id = _post_job(client, model_id, dims, geometry=_geometry(list(dims), affine)).json()["job_id"]
    _wait_job(client, job_id)
    result = client.get(f"/jobs/{job_id}/result")
    with io.BytesIO(result.content) as bio:
        with gzip.GzipFile(fileobj=bio) as gz:
            nii_bytes = gz.read()
    img = nib.Nifti1Image.from_bytes(nii_bytes)
    np.testing.assert_allclose(img.affine, np.array(affine).reshape(4, 4))


def test_cancel_job():
    clear_jobs()
    model_id = _seed_segmentation_model()
    client = TestClient(app)
    started = threading.Event()
    release = threading.Event()

    def _fake(_mid, input_data):
        started.set()
        release.wait(timeout=5)
        return (input_data > 0.5).astype(np.uint8)

    engine.run_inference = _fake
    job_id = _post_job(client, model_id).json()["job_id"]
    assert started.wait(timeout=5)
    cancel = client.delete(f"/jobs/{job_id}")
    assert cancel.status_code == 200
    assert cancel.json()["status"] == "cancelled"
    release.set()
    poll = _wait_job(client, job_id)
    assert poll.json()["status"] == "cancelled"
    result = client.get(f"/jobs/{job_id}/result")
    assert result.status_code == 409


def test_get_job_not_found():
    client = TestClient(app)
    response = client.get("/jobs/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404


def test_submit_job_rejects_bad_dimensions():
    clear_jobs()
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    response = client.post(
        "/jobs",
        files={"file": ("volume.raw", _raw_volume((8, 8, 4)), "application/octet-stream")},
        data={"dimensions": "[8,8]", "model_id": model_id},
    )
    assert response.status_code == 400


def test_job_poll_is_not_rate_limited():
    clear_jobs()
    model_id = _seed_segmentation_model()
    client = TestClient(app)
    engine.run_inference = lambda _mid, data: (data > 0.5).astype(np.uint8)
    job_id = _post_job(client, model_id).json()["job_id"]
    _wait_job(client, job_id)
    for _ in range(80):
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200


# ---- health, version, model detail tests ----


def test_health_returns_ok():
    _seed_segmentation_model()
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["loaded_models"] == 1


def test_version_returns_fields():
    client = TestClient(app)

    response = client.get("/version")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "neuroview-backend"
    assert "version" in body
    assert "model_pack_version" in body


def test_get_model_returns_detail():
    model_id = _seed_segmentation_model()
    client = TestClient(app)

    response = client.get(f"/models/{model_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == model_id
    assert body["name"] == "Test Seg Model"
    assert "description" in body


def test_get_model_not_found():
    client = TestClient(app)

    response = client.get("/models/nonexistent")
    assert response.status_code == 404
    assert response.json()["error"] == "Unknown model"


def test_health_includes_deploy_fields():
    client = TestClient(app)
    body = client.get("/health").json()
    assert "ready" in body
    assert "device" in body
    assert "models_dir" in body


def test_reload_disabled_without_token():
    client = TestClient(app)
    response = client.post("/reload")
    assert response.status_code == 404


def test_reload_rejects_bad_token():
    import main as mainmod
    from dataclasses import replace

    previous = mainmod.settings
    try:
        mainmod.settings = replace(previous, reload_token="secret")
        client = TestClient(app)
        response = client.post("/reload", headers={"X-Reload-Token": "wrong"})
        assert response.status_code == 401
    finally:
        mainmod.settings = previous


def test_admin_page_served():
    client = TestClient(app)
    response = client.get("/admin")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert b"NeuroView checkpoints" in response.content


def test_admin_list_packs():
    client = TestClient(app)
    response = client.get("/admin/api/packs")
    assert response.status_code == 200
    body = response.json()
    assert "packs" in body
    assert "admin_enabled" in body


def test_admin_install_requires_token(tmp_path):
    import main as mainmod
    from dataclasses import replace

    previous = mainmod.settings
    previous_dir = engine.models_dir
    try:
        mainmod.settings = replace(previous, reload_token="secret")
        engine.models_dir = str(tmp_path)
        client = TestClient(app)
        files = {
            "files": ("model.json", b'{"checkpoint_name":"w.pt","engine":"torch","method":"segmentation"}', "application/json"),
        }
        response = client.post("/admin/api/packs", data={"model_id": "t1"}, files=files)
        assert response.status_code == 401
    finally:
        mainmod.settings = previous
        engine.models_dir = previous_dir


def test_admin_install_and_delete_pack(tmp_path):
    import main as mainmod
    from dataclasses import replace

    previous = mainmod.settings
    previous_dir = engine.models_dir
    try:
        mainmod.settings = replace(previous, reload_token="secret")
        engine.models_dir = str(tmp_path)
        client = TestClient(app)
        headers = {"X-Reload-Token": "secret"}
        files = [
            ("files", ("model.json", b'{"checkpoint_name":"w.pt","engine":"torch","method":"segmentation"}', "application/json")),
            ("files", ("w.pt", b"not-real-weights", "application/octet-stream")),
        ]
        created = client.post("/admin/api/packs", data={"model_id": "t1"}, files=files, headers=headers)
        assert created.status_code == 200, created.text
        assert (tmp_path / "t1" / "model.json").is_file()
        listed = client.get("/admin/api/packs").json()["packs"]
        assert any(p["id"] == "t1" for p in listed)
        deleted = client.delete("/admin/api/packs/t1", headers=headers)
        assert deleted.status_code == 200
        assert not (tmp_path / "t1").exists()
    finally:
        mainmod.settings = previous
        engine.models_dir = previous_dir


def test_reload_scans_empty_dir(tmp_path):
    import main as mainmod
    from dataclasses import replace

    previous = mainmod.settings
    previous_dir = engine.models_dir
    try:
        mainmod.settings = replace(previous, reload_token="secret")
        engine.models_dir = str(tmp_path)
        client = TestClient(app)
        response = client.post("/reload", headers={"X-Reload-Token": "secret"})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["loaded_models"] == 0
        assert body["models_dir"] == str(tmp_path)
    finally:
        mainmod.settings = previous
        engine.models_dir = previous_dir
