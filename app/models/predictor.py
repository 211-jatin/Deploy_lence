import sys
import torch
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from app.models.risknet import RiskNet

DATA_DIR  = Path(__file__).resolve().parent.parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "saved_models"


class RiskPredictor:

    def __init__(self):
        self.model = RiskNet(input_size=5)
        self.X_min = np.load(DATA_DIR / "X_min.npy")
        self.X_max = np.load(DATA_DIR / "X_max.npy")

        self.model.load_state_dict(
            torch.load(MODEL_DIR / "risknet.pt",
                       map_location=torch.device("cpu"))
        )
        self.model.eval()
        print("RiskNet loaded successfully")

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.X_min) / (self.X_max - self.X_min + 1e-8)

    def _get_risk_level(self, score: float) -> str:
        if score < 0.3:
            return "LOW"
        elif score < 0.7:
            return "MEDIUM"
        return "HIGH"

    def _get_action(self, risk_level: str) -> str:
        return {
            "LOW"    : "AUTO_DEPLOY",
            "MEDIUM" : "CANARY_DEPLOY",
            "HIGH"   : "HOLD_FOR_REVIEW"
        }[risk_level]

    def _get_confidence(self, score: float, risk_level: str) -> float:
        if risk_level == "LOW":
            return round(1.0 - (score / 0.3), 4)
        elif risk_level == "MEDIUM":
            return round(abs(score - 0.5) / 0.2, 4)
        return round((score - 0.7) / 0.3, 4)

    def predict(self, features: dict) -> dict:
        X = np.array([[
            features["lines_added"],
            features["lines_removed"],
            features["files_changed"],
            features["test_coverage_delta"],
            features["deployment_hour"]
        ]], dtype=np.float32)

        X_norm  = self._normalize(X)
        tensor  = torch.tensor(X_norm, dtype=torch.float32)

        with torch.no_grad():
            risk_score = self.model(tensor).item()

        risk_level = self._get_risk_level(risk_score)

        return {
            "risk_score" : round(risk_score, 4),
            "risk_level" : risk_level,
            "action"     : self._get_action(risk_level),
            "confidence" : self._get_confidence(risk_score, risk_level)
        }


predictor = RiskPredictor()


if __name__ == "__main__":
    test_pr = {
        "lines_added"         : 500,
        "lines_removed"       : 200,
        "files_changed"       : 25,
        "test_coverage_delta" : -0.15,
        "deployment_hour"     : 23
    }
    print(predictor.predict(test_pr))