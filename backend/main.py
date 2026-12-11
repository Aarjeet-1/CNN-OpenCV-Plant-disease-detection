"""HTTP API and the page that calls it.

    virtual_env/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from tensorflow import keras

from backend.auth import AuthStore
from backend.imaging import (
    IMAGE_SIZE,
    decode_image,
    encode_jpeg,
    estimate_blur_score,
    estimate_lesion_percent,
    prepare_rgb,
    resize_rgb,
)
from backend.remedies import list_remedies, lookup
from backend.severity import analyze as analyze_severity

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "plant_disease.keras"
META_PATH = ROOT / "models" / "model_meta.json"
LEAF_GATE_PATH = ROOT / "models" / "leaf_gate.keras"
LEAF_GATE_META_PATH = ROOT / "models" / "leaf_gate_meta.json"
FRONTEND = ROOT / "frontend"
MAX_BYTES = 8 * 1024 * 1024
BLUR_SCORE_THRESHOLD = 115.0

_model: keras.Model | None = None
_meta: dict | None = None
_leaf_gate: keras.Model | None = None
_leaf_gate_meta: dict | None = None
_auth_store: AuthStore | None = None


def auth_store() -> AuthStore:
    if _auth_store is None:
        raise HTTPException(status_code=503, detail="Authentication is not ready yet.")
    return _auth_store


def require_user(request: Request) -> dict:
    token = request.cookies.get("session_id")
    user = auth_store().get_user_by_session(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    return user


def load_artifacts() -> None:
    global _model, _meta, _leaf_gate, _leaf_gate_meta
    if not MODEL_PATH.is_file() or not META_PATH.is_file():
        _model = None
        _meta = None
    else:
        _model = keras.models.load_model(MODEL_PATH)
        _meta = json.loads(META_PATH.read_text())
    if not LEAF_GATE_PATH.is_file() or not LEAF_GATE_META_PATH.is_file():
        _leaf_gate = None
        _leaf_gate_meta = None
        return
    _leaf_gate = keras.models.load_model(LEAF_GATE_PATH)
    _leaf_gate_meta = json.loads(LEAF_GATE_META_PATH.read_text())


def blur_quality(score: float, threshold: float) -> str:
    if score < threshold:
        return "Blurry"
    if score < threshold * 1.35:
        return "Acceptable"
    return "Sharp"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _auth_store
    _auth_store = AuthStore(ROOT / "data" / "bamey.db")
    load_artifacts()
    yield


app = FastAPI(title="Bamey plant disease API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "leaf_gate_loaded": _leaf_gate is not None,
        "classes": (_meta or {}).get("classes", []),
    }


@app.get("/api/model")
def model_info(request: Request) -> dict:
    require_user(request)
    if _meta is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model yet. Run: virtual_env/bin/python -m backend.train",
        )
    return _meta


@app.post("/api/model/reload")
def reload_model(request: Request) -> dict:
    require_user(request)
    load_artifacts()
    if _model is None:
        raise HTTPException(status_code=503, detail="Model files are not ready.")
    return {"loaded": True, "classes": _meta.get("classes", [])}


@app.get("/api/remedies")
def remedies(request: Request) -> dict:
    require_user(request)
    known = set((_meta or {}).get("classes", []))
    items = []
    for item in list_remedies():
        items.append({**item, "model_can_detect": item["label"] in known})
    return {"remedies": items}


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...)) -> dict:
    require_user(request)
    if _model is None or _meta is None:
        raise HTTPException(
            status_code=503,
            detail="The model is not trained yet. Run virtual_env/bin/python -m backend.train",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The upload was empty.")
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="Please upload an image smaller than 8 MB.")

    try:
        bgr = decode_image(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    image_size = int(_meta.get("image_size", IMAGE_SIZE))
    full_frame = resize_rgb(bgr, image_size)
    blur_score = estimate_blur_score(bgr)
    quality = blur_quality(blur_score, BLUR_SCORE_THRESHOLD)
    if blur_score < BLUR_SCORE_THRESHOLD:
        preview = base64.b64encode(encode_jpeg(full_frame)).decode("ascii")
        return {
            "is_leaf": False,
            "leaf_confidence": None,
            "rejected": True,
            "rejected_reason": "blurry",
            "blur_score": round(float(blur_score), 2),
            "blur_threshold": BLUR_SCORE_THRESHOLD,
            "blur_quality": quality,
            "message": (
                "This photo looks blurry, so the model may guess incorrectly. "
                "Retake it in good light and keep the leaf in sharp focus."
            ),
            "preview": f"data:image/jpeg;base64,{preview}",
        }

    leaf_confidence = None
    if _leaf_gate is not None and _leaf_gate_meta is not None:
        leaf_score = _leaf_gate.predict(
            np.expand_dims(full_frame.astype(np.float32), axis=0),
            verbose=0,
        )[0][0]
        leaf_confidence = round(float(leaf_score), 4)
        threshold = float(_leaf_gate_meta.get("threshold", 0.5))
        if leaf_confidence < threshold:
            preview = base64.b64encode(encode_jpeg(full_frame)).decode("ascii")
            return {
                "is_leaf": False,
                "leaf_confidence": leaf_confidence,
                "rejected": True,
                "rejected_reason": "non_leaf",
                "blur_score": round(float(blur_score), 2),
                "blur_threshold": BLUR_SCORE_THRESHOLD,
                "blur_quality": quality,
                "message": (
                    "This photo does not look like a plant leaf, so no disease was called. "
                    "Upload a close picture of a single leaf."
                ),
                "preview": f"data:image/jpeg;base64,{preview}",
            }

    try:
        rgb, cropped = prepare_rgb(bgr, image_size)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    batch = np.expand_dims(rgb.astype(np.float32), axis=0)
    probabilities = _model.predict(batch, verbose=0)[0]
    order = np.argsort(probabilities)[::-1]
    classes: list[str] = _meta["classes"]

    top = []
    for index in order[:3]:
        info = lookup(classes[int(index)])
        top.append(
            {
                "label": info["label"],
                "plant": info["plant"],
                "condition": info["condition"],
                "healthy": info["healthy"],
                "confidence": round(float(probabilities[index]), 4),
            }
        )

    best = top[0]
    guide = lookup(best["label"])
    uncertain = best["confidence"] < 0.55
    lesion_percent = estimate_lesion_percent(rgb)
    severity = analyze_severity(
        best["condition"], best["healthy"], best["confidence"], lesion_percent
    )
    preview = base64.b64encode(encode_jpeg(rgb)).decode("ascii")
    return {
        "plant": guide["plant"],
        "condition": guide["condition"],
        "label": guide["label"],
        "healthy": guide["healthy"],
        "pathogen": guide["pathogen"],
        "confidence": best["confidence"],
        "uncertain": uncertain,
        "severity": severity,
        "blur_score": round(float(blur_score), 2),
        "blur_threshold": BLUR_SCORE_THRESHOLD,
        "blur_quality": quality,
        "summary": guide["summary"],
        "steps": guide["steps"],
        "prevention": guide["prevention"],
        "alternatives": top[1:],
        "is_leaf": True,
        "leaf_confidence": leaf_confidence,
        "rejected": False,
        "leaf_cropped": cropped,
        "preview": f"data:image/jpeg;base64,{preview}",
    }


class SignupRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


@app.get("/api/auth/me")
def auth_me(request: Request) -> dict:
    user = require_user(request)
    return {"user": user}


@app.post("/api/auth/signup")
def signup(user: SignupRequest, response: Response) -> dict:
    store = auth_store()
    name = user.name.strip()
    email = user.email.strip().lower()
    password = user.password
    if len(name) < 2:
        raise HTTPException(status_code=400, detail="Name must be at least 2 characters.")
    if len(password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")

    try:
        created = store.create_user(name, email, password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session_id = store.create_session(created["id"])
    response.set_cookie(
        "session_id",
        session_id,
        httponly=True,
        secure=False,
        samesite="lax",
        max_age=30 * 24 * 60 * 60,
    )
    return {"user": created}


@app.post("/api/auth/login")
def login(user: LoginRequest, response: Response) -> dict:
    store = auth_store()
    email = user.email.strip().lower()
    db_user = store.authenticate(email, user.password)
    if db_user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    session_id = store.create_session(db_user["id"])
    response.set_cookie(
        "session_id",
        session_id,
        httponly=True,
        secure=False,
        samesite="lax",
        max_age=30 * 24 * 60 * 60,
    )
    return {"user": db_user}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response) -> dict:
    session_id = request.cookies.get("session_id")
    auth_store().delete_session(session_id)
    response.delete_cookie("session_id")
    return {"ok": True}


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
