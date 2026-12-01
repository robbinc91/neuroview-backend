# 🧠 NeuroView AI Engine

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-teal) ![PyTorch](https://img.shields.io/badge/PyTorch-Supported-orange) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Supported-orange)

**NeuroView AI Engine** is a high-performance, framework-agnostic inference server designed for medical imaging analysis. It provides a unified REST API to run deep learning models built in **PyTorch** or **TensorFlow/Keras** on NIfTI MRI data.

This service is designed to be **frontend-agnostic**, serving segmentation masks and classification results to any connected client (Web, Desktop, or CLI).

---

## ✨ Core Features

* **Hybrid Engine:** Seamlessly loads and runs both **PyTorch** and **TensorFlow (Keras)** models in the same environment.
* **Flexible Loading Strategies:** Supports loading models via:
    * **Compiled/Saved Files:** TorchScript (`.pt`) or Keras SavedModel/H5.
    * **Source Code:** Raw Python class definitions + Weight files (State Dicts).
* **Dynamic Model Discovery:** Automatically scans the `/models` directory at startup to register available checkpoints. No code changes required to add new models.
* **Custom Object Support:** Dynamically imports and registers custom Keras layers/loss functions defined in external Python scripts.
* **Workflow Abstraction:** Automatically handles pre-processing and post-processing differences between frameworks, exposing a standardized API for:
    * **Segmentation:** Returns compressed NIfTI (`.nii.gz`) masks.
    * **Classification:** Returns JSON probability maps.
* **Hot-Pluggable Architecture:** Each model is self-contained in its own directory with its own configuration.

---

## 🚀 Deploy (recommended)

**Do not put checkpoints in the image.** The container is the API; `models/` is a bind mount. You can ship today with an empty pack and drop `.pt` / `.pth` files later without rebuilding.

| Option | When to use |
| --- | --- |
| **Docker Compose + volume (this repo)** | Default. Local, a GPU VM (RunPod / Lambda / GCE), or any host with Docker. |
| Bake weights into the image | Avoid. Multi-GB rebuilds every time a model changes. |
| Railway / Render / Fly free tier | Poor fit: no GPU, small request bodies, short timeouts. |
| Download from S3 on boot | Optional later; same `MODELS_DIR` layout. |

### CPU (bring-up, no weights yet)

```bash
cp .env.example .env   # already has HOST_PORT=8001 and RELOAD_TOKEN
./start.sh
curl http://localhost:8001/health
```

| Script | What it does |
| --- | --- |
| `./start.sh` | `docker compose up -d --build` |
| `./restart.sh` | restart the running container (no rebuild) |
| `./rebuild.sh` | rebuild image and start |
| `./stop.sh` | `docker compose down` |
| `./logs.sh` | follow container logs |
| `./status.sh` | `compose ps` + `/health` |
| `./start-gpu.sh` | same as start, GPU image |

Docker publishes **8001** (`HOST_PORT` in `.env`). Point NeuroScan at `http://<this-pc-ip>:8001`. Checkpoint UI: `http://<this-pc-ip>:8001/admin` (paste `RELOAD_TOKEN`).

### GPU (when you have real 3D models)

Host needs [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

```bash
./start-gpu.sh
```

`GET /health` should show `"device": "cuda"`.

### Add checkpoints later

Open **http://localhost:8001/admin** (Packs / Upload / Server). Upload a zip or `model.json` + weight file, then Reload. Or copy a folder into `models/` (see `models/README.md`) and reload.

```bash
curl -X POST -H "X-Reload-Token: $RELOAD_TOKEN" http://localhost:8001/reload
```

Use **one Uvicorn worker** (already set in the Dockerfile). Jobs and loaded models live in process memory.

### Local Python (dev)

```bash
pip install -r requirements.txt
python main.py
```

---

## 🛠️ Installation

### Prerequisites

* Python 3.11+
* Docker (for deploy)
* NVIDIA driver + Container Toolkit (optional, GPU image)

### Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/robbinc91/neuroview-backend
    cd neuroview-backend
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Server:**
    ```bash
    python main.py
    # OR directly via Uvicorn
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
    ```

---

## 📂 Model Management

To add a new model, you do not need to modify the server code. Simply create a new folder inside `models/` and add a `model.json` configuration file.

### Directory Structure

Each model must have its own folder containing the checkpoint, configuration, and any custom scripts.

```text
models/
├── brain_tumor_seg/           # Standard TorchScript Model
│   ├── model.json             # Configuration
│   └── checkpoint.pt          # PyTorch TorchScript file
│
├── lung_nodule_keras/         # Keras Model with Custom Objects
│   ├── model.json             # Configuration
│   ├── unet_v2.h5             # Keras H5 file
│   └── my_metrics.py          # Custom Python script
│
└── experimental_torch/        # PyTorch Model from Source Class
    ├── model.json             # Configuration
    ├── weights.pth            # State Dict
    └── architecture.py        # Python file defining the class

```

### Configuration (`model.json`)

The `model.json` file tells the engine how to load and run the model.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `checkpoint_name` | `string` | Yes | Filename of the model weight file (e.g., `model.pt`, `weights.h5`). |
| `engine` | `string` | Yes | Framework used: `"torch"` or `"keras"`. |
| `method` | `string` | Yes | Workflow type: `"segmentation"` or `"classification"`. |
| `binary` | `boolean` | No | (Segmentation only) `true` if output is binary (0/1), `false` for multi-class. |
| `final_layer` | `string` | No | Activation to apply if missing from model: `"sigmoid"`, `"softmax"`, or `"none"`. |
| `custom_objects` | `dict` | No | Map of Keras object names to Python filenames. |
| **Advanced** |  |  | **For loading models from Python Class Definitions:** |
| `python_file` | `string` | No | Filename containing the model class definition (e.g., `arch.py`). |
| `class_name` | `string` | No | The name of the class to instantiate (e.g., `UNet`). |
| `model_args` | `dict` | No | Arguments to pass to the class constructor (e.g., `{"in_channels": 1}`). |

---

## 🏗️ Advanced: Loading Models from Source

The engine supports loading models defined in raw Python code, which is useful when you have the weights (`state_dict`) but not a compiled TorchScript or Keras SavedModel.

### Scenario A: PyTorch Class + State Dict

If you have a `weights.pth` and a `model.py` file:

1. `models/my_model/model.json**`

```json
{
  "checkpoint_name": "weights.pth",
  "method": "segmentation",
  "engine": "torch",
  "python_file": "architecture.py",
  "class_name": "MyUNet",
  "model_args": {
    "in_channels": 1,
    "classes": 2
  }
}

```

2. `models/my_model/architecture.py**`

```python
import torch.nn as nn
class MyUNet(nn.Module):
    def __init__(self, in_channels, classes):
        super().__init__()
        # ... definition

```

### Scenario B: Keras Subclassed Model + Weights

If you use Model Subclassing in Keras and only have weights:

1. `models/keras_sub/model.json**`

```json
{
  "checkpoint_name": "weights.h5",
  "method": "classification",
  "engine": "keras",
  "python_file": "resnet3d.py",
  "class_name": "ResNet3D",
  "model_args": { "depth": 50 }
}

```

---

## 🔌 API Reference

### 1. List Available Models

Retrieves the metadata for all loaded models.

* **Endpoint:** `GET /models`
* **Response:** JSON array of model objects
```json
[
  {
    "id": "brain_tumor_seg",
    "name": "Brain Tumor Segmentation",
    "description": "Segmentation model using torch",
    "method_id": "brain_tumor_seg",
    "method_name": "Brain Tumor Segmentation"
  }
]
```

### 2. Get Model Details

* **Endpoint:** `GET /models/{model_id}`
* **Response:** Single model object (same shape as items in `GET /models`)

### 3. Run Inference (multipart)

Uploads a raw voxel buffer and returns a segmentation mask.

* **Endpoint:** `POST /predict`
* **Content-Type:** `multipart/form-data`
* **Form fields:**
  - `file`: raw binary voxel buffer (named `volume.raw`)
  - `dimensions`: JSON stringified array, e.g. `"[256,256,160]"`
  - `model_id`: model ID from `GET /models`
  - `geometry` (optional): JSON string with `affine_row_major`, `space`, `notes`
* **Response:** `Content-Type: application/octet-stream`, body is a `.nii.gz` file

### 4. Run Inference (JSON)

Same as `POST /predict` but accepts a JSON body with base64-encoded voxels.

* **Endpoint:** `POST /predict-json`
* **Content-Type:** `application/json`
* **Body:**
```json
{
  "file_base64": "<base64-encoded raw voxel bytes>",
  "dimensions": [256, 256, 160],
  "model_id": "brain_tumor_seg"
}
```
* **Response:** `Content-Type: application/octet-stream`, body is a `.nii.gz` file

### 5. Async Job API (NeuroScan desktop contract)

Same multipart body as `POST /predict`. The app posts here first and falls back to `/predict` only on 404/405.

* **Submit:** `POST /jobs` (`multipart/form-data`: `file`, `dimensions`, `model_id`, optional `geometry`)
  - Returns `200` with `{ "job_id", "id", "status": "queued", "progress": 0, ... }`
* **Poll:** `GET /jobs/{job_id}`
  - `status`: `queued` | `running` | `completed` | `failed` | `cancelled`
  - `progress`: 0–100
  - completed jobs include `result_url` (`/jobs/{id}/result`)
* **Result:** `GET /jobs/{job_id}/result` — NIfTI `.nii.gz` bytes
* **Cancel:** `DELETE /jobs/{job_id}`

### 6. Utility Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | `{"status": "ok", "loaded_models": N, "ready": bool, "device": "cpu\|cuda", "models_dir": "..."}` — `status` is `ok` even with zero models so the container can boot before checkpoints exist |
| `GET /version` | `{"service": "neuroview-backend", "version": "1.0.0", "model_pack_version": "dev"}` |
| `POST /reload` | Rescan `MODELS_DIR`. Requires header `X-Reload-Token` matching `RELOAD_TOKEN`. `404` if the token is unset |



---

## 🧩 Custom Objects (Keras)

If your Keras model uses custom layers, metrics, or loss functions, you must define them in separate Python files inside the model's directory.

**Rules:**

1. The Python file must be named exactly as referenced in `model.json` (or map the key in `model.json` to the filename).
2. The function or class inside the Python file must match the filename.

**Example:**
If `model.json` contains `"dice_score": "my_metric"`, the engine looks for `models/{model_id}/my_metric.py` and imports `my_metric`.

```python
# my_metric.py
import tensorflow as tf

def my_metric(y_true, y_pred):
    return score

```

---

## ⚠️ Limitations & Notes

* **Input Dimensions:** The engine automatically adds a batch dimension `(1, D, H, W)` before inference and removes it after. Ensure your models expect 4D (or 5D for Keras channel-last) inputs.
* **Concurrency:** Inference is currently blocking (per request). For high-load production environments, consider integrating a task queue (Celery/Redis) behind this API.
* **Security:** Loading models from Python source files involves dynamic execution of code (`importlib`). Ensure you only add models from trusted sources to the `/models` directory.

---

## 📄 License

Distributed under the MIT License.
