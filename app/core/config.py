from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME            : str   = "DeployLens"
    APP_VERSION         : str   = "1.0.0"
    APP_DESCRIPTION     : str   = "AI-powered pre-deployment risk assessment"
    MODEL_PATH          : str   = "saved_models/risknet.pt"
    RISK_LOW_THRESHOLD  : float = 0.3
    RISK_HIGH_THRESHOLD : float = 0.7
    WEBHOOK_SECRET      : str   = "deploylens123"
    GITHUB_TOKEN        : str   = "git_toekn"
    GEMINI_API_KEY      : str   = "apikey"

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent.parent / ".env"),
        extra="ignore"
    )


settings = Settings()