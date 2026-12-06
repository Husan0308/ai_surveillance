from __future__ import annotations

from contextlib import asynccontextmanager
import hmac

import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from services.api_service.app.config import load_settings
from services.api_service.app.ml_client import MLServiceClient, MLServiceUnavailable

settings = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = MLServiceClient(
        base_url=settings.ml_base_url,
        timeout_seconds=settings.ml_timeout_seconds,
        access_token=settings.access_token,
    )
    app.state.ml_client = client
    try:
        yield
    finally:
        await client.close()


app = FastAPI(
    title="AI Surveillance API Service",
    version="0.1.0",
    lifespan=lifespan,
)


def _authorized(header: str | None) -> bool:
    if not settings.access_token:
        return True
    scheme, _, supplied = (header or "").partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(
        supplied, settings.access_token
    )


@app.middleware("http")
async def authenticate_api_requests(request: Request, call_next):
    if request.url.path != "/health" and not _authorized(request.headers.get("authorization")):
        return JSONResponse(
            {"detail": "unauthorized"}, status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return await call_next(request)


def get_ml_client(request: Request) -> MLServiceClient:
    return request.app.state.ml_client


def service_unavailable(exc: MLServiceUnavailable) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "service": "ml_service",
            "status": "unavailable",
            "reason": str(exc),
        },
    )


@app.get("/health")
async def health(request: Request) -> dict:
    try:
        ml = await get_ml_client(request).health()
        return {"service": "api_service", "status": "ok", "process_status": "running",
                "ml_accessible": True, "ml_status": ml.get("status", "unknown"),
                "analytics_status": ml.get("analytics_status", "unknown"),
                "six_camera_readiness": ml.get("six_camera_readiness", "unknown")}
    except MLServiceUnavailable:
        return {"service": "api_service", "status": "ok", "process_status": "running",
                "ml_accessible": False, "ml_status": "unavailable",
                "analytics_status": "unavailable", "six_camera_readiness": "unknown"}


@app.get("/api/v1/ml/health")
async def ml_health(request: Request) -> dict:
    try:
        return await get_ml_client(request).health()
    except MLServiceUnavailable as exc:
        raise service_unavailable(exc) from exc


def main() -> None:
    uvicorn.run(
        "services.api_service.app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        access_log=False,
        timeout_graceful_shutdown=2,
    )


if __name__ == "__main__":
    main()
