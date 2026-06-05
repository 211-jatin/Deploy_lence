import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.core.config import settings
from app.api.routes import router
from app.api.webhook import webhook_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"\n{'='*45}")
    print(f"  {settings.APP_NAME} v{settings.APP_VERSION}")
    print(f"  Model ready for predictions")
    print(f"{'='*45}\n")
    yield
    print("Shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    lifespan=lifespan
)

app.include_router(router)
app.include_router(webhook_router)


@app.get("/")
def root():
    return {
        "app"     : settings.APP_NAME,
        "version" : settings.APP_VERSION,
        "status"  : "running"
    }