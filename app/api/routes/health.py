"""Health-check route."""

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings

router = APIRouter()
settings = get_settings()


class HealthResponse(BaseModel):
    status: str
    version: str
    app: str


@router.get("", response_model=HealthResponse, summary="Health check")
async def health():
    """Returns 200 when the gateway is running."""
    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        app=settings.APP_NAME,
    )
