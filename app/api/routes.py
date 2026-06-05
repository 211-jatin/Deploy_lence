import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import APIRouter, HTTPException
from app.schemas.prediction import PRFeatures, PredictionResponse
from app.models.predictor import predictor

router = APIRouter(prefix="/api/v1", tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse)
def predict(pr: PRFeatures):
    try:
        result = predictor.predict(pr.model_dump())
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predict/sample")
def sample_prediction():
    sample = {
        "lines_added"         : 500,
        "lines_removed"       : 200,
        "files_changed"       : 25,
        "test_coverage_delta" : -0.15,
        "deployment_hour"     : 23
    }
    result = predictor.predict(sample)
    return {"input": sample, "prediction": result}