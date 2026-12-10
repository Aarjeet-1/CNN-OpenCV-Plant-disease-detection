"""Turn a prediction plus a visual lesion estimate into a severity reading.

This is a heuristic aid, not a plant-pathology measurement. The baseline comes
from the kind of disease; it is nudged by model confidence and by the share of
the leaf that OpenCV thinks looks discolored.
"""

from __future__ import annotations

HIGH = (
    "late blight",
    "huanglongbing",
    "greening",
    "mosaic virus",
    "yellow leaf curl",
    "esca",
    "measles",
)
MODERATE = (
    "blight",
    "rot",
    "rust",
    "spot",
    "scab",
    "mildew",
    "scorch",
    "mite",
)


def baseline_for(condition: str) -> float:
    text = condition.lower()
    if any(key in text for key in HIGH):
        return 0.85
    if any(key in text for key in MODERATE):
        return 0.55
    return 0.3


def level_from_score(score: float) -> str:
    if score < 0.4:
        return "Low"
    if score < 0.65:
        return "Moderate"
    return "High"


def analyze(
    condition: str,
    healthy: bool,
    confidence: float,
    lesion_percent: float | None,
) -> dict:
    if healthy:
        return {
            "level": "None",
            "score": 0.0,
            "lesion_percent": lesion_percent,
            "detail": "No active disease pattern was detected on this leaf.",
        }

    confidence = max(0.0, min(1.0, confidence))
    baseline = baseline_for(condition)
    score = baseline * (0.7 + 0.3 * confidence)

    pieces = []
    if lesion_percent is not None:
        visual = min(1.0, lesion_percent / 45.0)
        score = 0.65 * score + 0.35 * visual
        pieces.append(f"about {lesion_percent:.0f}% of the leaf looks discolored")
    else:
        pieces.append("a visual lesion estimate is not reliable for this photo")

    score = round(max(0.0, min(1.0, score)), 4)
    level = level_from_score(score)
    pieces.append(f"{round(confidence * 100)}% model confidence")
    detail = f"Estimated {level.lower()} severity: " + ", ".join(pieces) + "."

    return {
        "level": level,
        "score": score,
        "lesion_percent": lesion_percent,
        "detail": detail,
    }
