# Bamey — Plant Disease Clinic

Bamey is a small local web app that identifies plant leaf diseases from a photo and
returns the disease name, a severity estimate, and practical treatment steps.

You upload a leaf photo in the browser. The backend finds and crops the leaf with
OpenCV, sends it through a TensorFlow CNN (MobileNetV2 transfer learning), and maps
the prediction to a care guide built from the PlantVillage label set.

## What it does

- **Leaf detection (OpenCV):** crops to the leaf foreground, resizes to the model
  input, and prepares a preview of "what the model saw".
- **Classification (TensorFlow/Keras):** a MobileNetV2-based CNN fine-tuned on the
  PlantVillage grayscale images.
- **Severity estimate:** combines a per-disease baseline, model confidence, and an
  OpenCV discolored-leaf-area estimate (color photos) into `None / Low / Moderate / High`.
- **Treatment guidance:** the predicted label is matched to a care note with summary,
  causative organism, treatment steps, and prevention advice.

## Current model

| Item | Value |
| --- | --- |
| Architecture | MobileNetV2 (transfer learning) |
| Input size | 160 × 160 × 3 |
| Dataset variant | grayscale |
| Classes | 9 |
| Validation accuracy | 96.98% |
| Model file | `models/plant_disease.keras` |
| Metadata | `models/model_meta.json` |

Classes the current model can score:

- Apple___Apple_scab
- Apple___Black_rot
- Apple___Cedar_apple_rust
- Apple___healthy
- Blueberry___healthy
- Cherry_(including_sour)___Powdery_mildew
- Cherry_(including_sour)___healthy
- Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot
- Orange___Haunglongbing_(Citrus_greening)

The care guide (`backend/remedies.py`) contains notes for all 38 PlantVillage labels;
labels outside the 9 trained classes are shown as "Guide only".

## Project layout

```
project/
├── backend/
│   ├── main.py                   # FastAPI app: API endpoints + static frontend
│   ├── train.py                 # Training pipeline (OpenCV prep + CNN)
│   ├── train_leaf_gate.py       # Training of leaf validation (OpenCV prep + CNN)
│   ├── imaging.py              # OpenCV preprocessing, lesion estimate, JPEG encoding
│   ├── severity.py             # Severity heuristic
│   ├── remedies.py             # Care notes for the PlantVillage labels
│   └── requirements.txt
├── frontend/
│   ├── index.html      # Diagnose + care guide views
│   ├── app.js          # Upload, predict, render results
│   └── styles.css
├── models/
│   ├── plant_disease.keras
│   └── model_meta.json
    └── leaf_gate_meta.json
    └── leaf_gate.keras
├── plantvillage dataset/
│   ├── color/          # (empty in this checkout)
│   ├── segmented/      # (empty in this checkout)
│   └── grayscale/      # training images used by the saved model
└── virtual_env/        # Python virtual environment
```

## Requirements

- Python 3.10 (the bundled `virtual_env` targets 3.10)
- A C/C++ runtime is not required; `opencv-python-headless` bundles what it needs.
- Dependencies in `backend/requirements.txt` (pinned versions):

  | Package | Version | Purpose |
  | --- | --- | --- |
  | `tensorflow` | 2.22.0 | Building, training, and loading the CNN |
  | `opencv-python-headless` | 5.1.0.95 | Image decoding, leaf cropping, lesion estimate |
  | `fastapi` | 0.162.5 | Web API |
  | `uvicorn` | 0.54.0 | ASGI server that runs the API |
  | `python-multipart` | 0.0.32 | Parses uploaded image files |
  | `numpy` | 2.2.6 | Array handling for images and model input |

## Install the dependencies

All required libraries are listed in `backend/requirements.txt`. Install them with:

```bash
virtual_env/bin/pip install -r backend/requirements.txt
```

To build the environment from scratch:

```bash
# 1. Create the virtual environment (creates virtual_env/)
python3 -m venv virtual_env

# 2. Upgrade pip (recommended)
virtual_env/bin/pip install --upgrade pip

# 3. Install all required modules from the requirements file
virtual_env/bin/pip install -r backend/requirements.txt
```

Activate the environment if you prefer plain `python`/`pip` commands:

```bash
source virtual_env/bin/activate    # Linux / macOS
# virtual_env\Scripts\activate     # Windows (cmd) / PowerShell
pip install -r backend/requirements.txt
```

Everything is installed with `pip`, so no separate system packages are needed. The
first install (especially `tensorflow`) downloads a large wheel and can take a few
minutes.

> On systems where `python3` is not 3.10, point the venv at the right interpreter,
> e.g. `python3.10 -m venv virtual_env`.

## Run the app

From the project root:

```bash
virtual_env/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000> in your browser.

The model and metadata load automatically on startup. Stop the server with `Ctrl+C`.

Quick health check while it runs:

```bash
curl http://127.0.0.1:8000/api/health
```

## Train the model

Training is only needed if you change the dataset or class set. It runs from the
project root and writes `models/plant_disease.keras` plus `models/model_meta.json`.

```bash
virtual_env/bin/python -m backend.train
```

Training notes:

- It picks the dataset variant (`color`, else `segmented`, else `grayscale`) that has
  the most usable images, skipping class folders with fewer than 30 images.
- Images per class are capped (`MAX_PER_CLASS = 480`) to keep folders balanced.
- It trains the classifier head first, then fine-tunes the top MobileNetV2 layers.
- Validation accuracy, per-class accuracy, and run metadata are written to
  `models/model_meta.json`.

After training, reload the model in a running server:

```bash
curl -X POST http://127.0.0.1:8000/api/model/reload
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Server status, whether a model is loaded, class list |
| GET | `/api/model` | Model metadata (`model_meta.json`) |
| POST | `/api/model/reload` | Reload the model from disk |
| GET | `/api/remedies` | All care-guide entries |
| POST | `/api/predict` | Upload an image (`multipart/form-data`, field `file`); returns prediction, severity, and treatment |

`POST /api/predict` response highlights:

```jsonc
{
  "plant": "Apple",
  "condition": "Apple scab",
  "label": "Apple___Apple_scab",
  "healthy": false,
  "pathogen": "Venturia inaequalis",
  "confidence": 0.99,
  "uncertain": false,
  "severity": {
    "level": "Moderate",
    "score": 0.55,
    "lesion_percent": null,
    "detail": "Estimated moderate severity: ..."
  },
  "summary": "...",
  "steps": ["...", "..."],
  "prevention": "...",
  "alternatives": [{ "plant": "...", "condition": "...", "confidence": 0.01 }],
  "leaf_cropped": true,
  "preview": "data:image/jpeg;base64,..."
}
```

## Notes and limits

- Uploads are limited to 8 MB; JPG and PNG work best.
- The `lesion_percent` visual estimate is computed only for color photos. The bundled
  model is trained on grayscale images, so severity then relies on the disease
  baseline plus confidence.
- Severity is a heuristic aid, not a plant-pathology measurement.
- Guidance is general; it is not a substitute for a local extension diagnosis and
  does not recommend unregistered pesticide rates.
- TensorFlow may print CUDA/cuDNN warnings on machines without a GPU; these are
  harmless and the app runs on CPU.
