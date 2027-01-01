<div align="center">

# RetinaNet

Detect lung nodule candidates in 3D chest CT scans with MONAI RetinaNet.

[![PyPI](https://img.shields.io/pypi/v/lung-nodule-mlx)](https://pypi.org/project/lung-nodule-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/lung-nodule-mlx)](https://pypi.org/project/lung-nodule-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/lung-nodule-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/lung-nodule-mlx/blob/v0.4.2/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/retinanet-lung-nodule-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/lung-nodule-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/lung-nodule-mlx/main/docs/showcase.png" alt="Chest CT with the top lung nodule detection boxed, and a close-up of the nodule" width="100%"></a>

<sub>Top detection on a [LUNA16](https://zenodo.org/records/3723295) chest CT, CC BY 4.0.</sub>

[Model guide](https://medmlx.org/models/lung-nodule-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/retinanet-lung-nodule-mlx) · [Original model](https://github.com/Project-MONAI/model-zoo)

</div>

| Input | Output |
| :--- | :--- |
| 3D chest CT · NIfTI | Candidate boxes and scores in RAS mm |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `lung-nodule` | 84 MB | 5.9 GB | 512×512×281 chest CT resampled to the model grid |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "lung-nodule-mlx>=0.4.2"
```

## Run

```python
from lung_nodule_mlx import run

result = run(image_path="ct.nii.gz", output_dir="out")
print(result["outputs"]["detections"])
```

Weights download from `MedMLX/retinanet-lung-nodule-mlx` on first use; `medmlx setup lung-nodule`
downloads them ahead of time. For local weights, pass a folder containing
`network.safetensors` as `weights_path`.

To detect nodules in several CTs with one loaded network, use `load_model`. It takes
`weights_path` and `precision`; each `model.run` call takes the other arguments of `run`:

```python
from lung_nodule_mlx import load_model

with load_model() as model:
    for case in ["case1", "case2"]:
        model.run(image_path=f"{case}.nii.gz", output_dir=f"out/{case}")
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One scalar 3D chest CT in NIfTI, in Hounsfield units, with `mm`, `meter` or `micron` spatial units; unspecified units are taken as mm, as MONAI does |
| `output_dir` | Directory for `detections.json` and `bundle_detections.json`; created if missing |
| `weights_path` | Optional folder containing `network.safetensors` |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |
| `resample_raw_input` | `True` by default: resamples to the bundle's 0.703125 × 0.703125 × 1.25 mm grid first, so ordinary CT works. `False` requires input already on that grid |
| `precision` | `source-fp32` (default) uses FP32. For stride-1 3×3×3 convolutions, `fast-fp32` uses split FP16 and `fast-fp16` uses FP16. Normalization, 1×1 convolutions, heads and box decoding stay in FP32. |

| `resample_raw_input` | Preprocessing |
| :--- | :--- |
| `True` (default) | Resamples to the bundle grid first |
| `False` | The bundle's pre-resampled mode: reorients to RAS and scales intensities without resampling. Rejects images whose voxel axes are more than 1e-3 mm from the bundle grid or sheared, the cases where the bundle's resampling would change the image |

| Output | Content |
| :--- | :--- |
| `detections.json` | `medmlx.detections.v1` boxes in RAS millimeters. Each `cccwhd` box gives `(center_x, center_y, center_z, width, height, depth)` with a separate score for class 0 (`nodule`). |
| `bundle_detections.json` | MONAI rows in patient LPS millimeters. To convert centers to RAS, negate x and y. Box sizes stay the same. |

- `run` returns `{"outputs": {...}, "artifacts": {...}, "details": {...}}`. `artifacts` marks
  `detections.json` as boxes in image world (RAS) space and `bundle_detections.json` as boxes
  in patient (LPS) space; run metadata is in `details`.
- Invalid inputs raise `InvalidInputError`; missing or mismatched weights raise
  `AssetNotReadyError`.

### Limits

- DICOM series are not read.
- Boxes map through the affine with MONAI's opposite-corner convention, so on oblique
  affines they differ from a box enclosing all eight corners.

### Python API

```python
from pathlib import Path

from medmlx_core.runtime import import_mlx
from lung_nodule_mlx import RetinaNet, boxes_to_world, detections, predict_maps
from lung_nodule_mlx.medmlx import prepare_image

image, affine = prepare_image(Path("ct.nii.gz"))
mx = import_mlx()
network = RetinaNet(mx.load("network.safetensors"), mx=mx)
maps, padded_shape = predict_maps(image, network)
boxes, scores, labels = detections(maps, padded_shape, image.shape[2:])
world_ras = boxes_to_world(boxes, affine)
```

- Arrays are float32 NCDHW in MONAI's `(i, j, k)` order, and `detections` returns voxel
  boxes.
- Box selection uses stable NumPy top-k and needs no compiler. Tied scores keep their
  original order, so overlapping boxes can differ from MONAI runs when scores tie.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `lung-nodule` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `vision` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[vision,mcp]>=0.18.0"
medmlx doctor lung-nodule
medmlx describe lung-nodule
```

The boxes in `outputs/cli-nodules/detections.json` use RAS millimeters. The MONAI export uses LPS millimeters.

```sh
medmlx run lung-nodule image_path=ct.nii.gz output_dir=outputs/cli-nodules
```

## License

[Apache-2.0](https://github.com/MedMLX/lung-nodule-mlx/blob/v0.4.2/LICENSE). See [third-party notices](https://github.com/MedMLX/lung-nodule-mlx/blob/v0.4.2/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
