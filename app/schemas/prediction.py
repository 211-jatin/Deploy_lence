from pydantic import BaseModel, Field


class PRFeatures(BaseModel):
    lines_added         : int   = Field(..., ge=0)
    lines_removed       : int   = Field(..., ge=0)
    files_changed       : int   = Field(..., ge=0)
    test_coverage_delta : float = Field(..., ge=-1.0, le=1.0)
    deployment_hour     : int   = Field(..., ge=0, le=23)


class PredictionResponse(BaseModel):
    risk_score  : float = Field(..., ge=0.0, le=1.0)
    risk_level  : str
    action      : str
    confidence  : float = Field(..., ge=0.0, le=1.0)