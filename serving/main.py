from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

try:
    from .config import DEFAULT_CONFIG, ServingConfig
    from .inference import (
        aspect_letterbox,
        create_27view,
        fusion_result,
        image_to_tensor,
        inference_27view,
        load_model,
        logit_average,
        validate_bbox,
    )
except ImportError:
    from config import DEFAULT_CONFIG, ServingConfig
    from inference import (
        aspect_letterbox,
        create_27view,
        fusion_result,
        image_to_tensor,
        inference_27view,
        load_model,
        logit_average,
        validate_bbox,
    )


class HealthResponse(BaseModel):
    status: str
    model_name: str
    device: str
    num_classes: int
    num_views: int
    fusion: str


class PredictionResponse(BaseModel):
    predicted_index: int
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    image_width: int
    image_height: int
    bbox: tuple[float, float, float, float]
    num_views: int


def _decode_image(payload: bytes, config: ServingConfig) -> Image.Image:
    if not payload:
        raise ValueError("uploaded image is empty")

    try:
        with Image.open(BytesIO(payload)) as source:
            width, height = source.size
            if width <= 0 or height <= 0:
                raise ValueError(f"image has invalid size: {source.size}")
            if width * height > config.max_image_pixels:
                raise ValueError(
                    "image is too large: "
                    f"{width * height} pixels exceeds {config.max_image_pixels}"
                )
            source.load()
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("uploaded file is not a readable image") from exc


def _run_prediction(
    model: torch.nn.Module,
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    config: ServingConfig,
) -> dict[str, object]:
    validated_bbox = validate_bbox(image, bbox)
    views = create_27view(image, validated_bbox, config)
    letterboxed_views = aspect_letterbox(views, config)
    view_tensor = image_to_tensor(letterboxed_views, config)
    view_logits = inference_27view(model, view_tensor, config)
    averaged_logits = logit_average(view_logits)
    result = fusion_result(averaged_logits, config)
    return {
        **result,
        "image_width": image.width,
        "image_height": image.height,
        "bbox": validated_bbox,
        "num_views": config.num_views,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = DEFAULT_CONFIG
    app.state.config = config
    app.state.inference_lock = asyncio.Lock()
    app.state.model = load_model(config)
    try:
        yield
    finally:
        app.state.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


async def health(request: Request) -> HealthResponse:
    model = request.app.state.model
    config = request.app.state.config
    device = str(next(model.parameters()).device)
    return HealthResponse(
        status="ready",
        model_name=config.model_name,
        device=device,
        num_classes=config.num_classes,
        num_views=config.num_views,
        fusion="logit_average",
    )


async def predict(
    request: Request,
    image: UploadFile = File(...),
    x1: float = Form(...),
    y1: float = Form(...),
    x2: float = Form(...),
    y2: float = Form(...),
) -> PredictionResponse:
    config = request.app.state.config
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="file must have an image content type")

    payload = await image.read(config.max_upload_bytes + 1)
    await image.close()
    if len(payload) > config.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"image exceeds the {config.max_upload_bytes}-byte upload limit",
        )

    try:
        decoded_image = _decode_image(payload, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    bbox = (x1, y1, x2, y2)
    try:
        async with request.app.state.inference_lock:
            result = await run_in_threadpool(
                _run_prediction,
                request.app.state.model,
                decoded_image,
                bbox,
                config,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc

    return PredictionResponse(**result)


def create_app() -> FastAPI:
    api = FastAPI(
        title="Canine Skin Lesion Classifier",
        version="1.0.0",
        lifespan=lifespan,
    )
    api.add_api_route(
        "/health",
        health,
        methods=["GET"],
        response_model=HealthResponse,
    )
    api.add_api_route(
        "/predict",
        predict,
        methods=["POST"],
        response_model=PredictionResponse,
    )
    return api


app = create_app()


def run() -> None:
    """Run the API with a single worker so one model instance owns the GPU."""
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)


if __name__ == "__main__":
    run()
