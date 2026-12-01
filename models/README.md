# Model pack (mounted at deploy time)

Do **not** bake checkpoints into the Docker image. This directory is bind-mounted at `/app/models`.

The API starts with zero loaded models. `/health` stays `ok`; `/models` returns `[]`; inference returns `503` until a real checkpoint is present.

## Add a model later

```text
models/
  unet_brain_v1/
    model.json          # required
    checkpoint.pt       # name must match checkpoint_name in model.json
    architecture.py     # only if loading from a Python class + state dict
```

Minimal `model.json`:

```json
{
  "checkpoint_name": "checkpoint.pt",
  "engine": "torch",
  "method": "segmentation",
  "binary": true,
  "final_layer": "sigmoid",
  "name": "UNet Brain Mask",
  "description": "Whole-brain mask for T1 MRI.",
  "input_format": "Raw float32 voxel stream + dimensions [x,y,z]",
  "output_classes": ["0:background", "1:brain"]
}
```

Or use the admin UI at `http://localhost:8001/admin` (token from `.env`). Then either restart (`./restart.sh`) or:

```bash
curl -X POST -H "X-Reload-Token: $RELOAD_TOKEN" http://localhost:8001/reload
```

Weight files (`*.pt`, `*.pth`, `*.h5`, …) are gitignored. `example_*` folders are schema samples only — they have no real checkpoints.
