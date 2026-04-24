"""
ML Prediction API Routes
Exposes the trained ESG classifier via REST endpoints.
"""
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...core.logging import get_logger
from ...ml.esg_classifier import esg_classifier

router = APIRouter()
logger = get_logger("ml_api")


# ── Request / Response Models ──────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=5000,
                      description="Text snippet to classify")

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "The company reduced carbon emissions by 30% against its 2019 baseline."
            }
        }
    }


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict
    model_version: str = "tfidf_logreg_v1"


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100,
                             description="List of text snippets (max 100)")


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    count: int


class ModelInfoResponse(BaseModel):
    status: str
    model_type: str
    categories: List[str]
    description: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/info", response_model=ModelInfoResponse)
async def get_model_info():
    """Return metadata about the deployed ESG classification model."""
    return ModelInfoResponse(
        status="ready" if esg_classifier.is_ready() else "unavailable",
        model_type="TF-IDF + Logistic Regression",
        categories=["Environmental", "Social", "Governance"],
        description=(
            "Classifies ESG text into one of three categories using a "
            "TF-IDF vectoriser (10k features, bigrams) combined with a "
            "multi-class Logistic Regression model trained on curated ESG disclosures."
        ),
    )


@router.post("/predict", response_model=PredictResponse)
async def predict_esg_category(request: PredictRequest):
    """
    Classify a single text snippet into an ESG category.

    Returns the predicted label, confidence score, and full probability
    distribution across Environmental / Social / Governance.
    """
    if not esg_classifier.is_ready():
        raise HTTPException(
            status_code=503,
            detail="ESG classifier is not available. Check server logs.",
        )

    try:
        logger.info("ESG prediction request", text_len=len(request.text))
        result = esg_classifier.predict(request.text)
        return PredictResponse(
            label=result["label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
        )
    except Exception as exc:
        logger.error("Prediction failed", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@router.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest):
    """
    Classify up to 100 text snippets in a single request.
    More efficient than calling /predict repeatedly.
    """
    if not esg_classifier.is_ready():
        raise HTTPException(
            status_code=503,
            detail="ESG classifier is not available. Check server logs.",
        )

    try:
        logger.info("ESG batch prediction", count=len(request.texts))
        results = esg_classifier.predict_batch(request.texts)
        predictions = [
            PredictResponse(
                label=r["label"],
                confidence=r["confidence"],
                probabilities=r["probabilities"],
            )
            for r in results
        ]
        return BatchPredictResponse(predictions=predictions, count=len(predictions))
    except Exception as exc:
        logger.error("Batch prediction failed", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}")
