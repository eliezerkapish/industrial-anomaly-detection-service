"""FastAPI inference service for industrial pressure anomaly detection."""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field

DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", "pressure_anomaly.onnx"))


class PredictionRequest(BaseModel):
    """Input features matching the IsolationForest ONNX training schema."""

    roll_mean: float = Field(..., description="Rolling window mean pressure (PSI).")
    roll_std: float = Field(..., description="Rolling window standard deviation (PSI).")
    roll_min: float = Field(..., description="Rolling window minimum pressure (PSI).")
    roll_max: float = Field(..., description="Rolling window maximum pressure (PSI).")
    is_sensor_fault: int = Field(
        0,
        ge=0,
        le=1,
        description="Binary sensor fault indicator (1 if fault/Bad/-32768, else 0).",
    )


class PredictionResponse(BaseModel):
    """Anomaly prediction and decision score returned by the ONNX model."""

    is_anomaly: bool = Field(..., description="True when the model flags an anomaly.")
    prediction: int = Field(
        ...,
        description="Raw IsolationForest label (1 = normal, -1 = anomaly).",
    )
    anomaly_score: float = Field(
        ...,
        description="Model decision score (lower values indicate stronger anomalies).",
    )


def _resolve_model_path() -> Path:
    """Resolve the ONNX model file from MODEL_PATH or common repo locations."""
    candidates = [DEFAULT_MODEL_PATH, Path("models/pressure_anomaly.onnx")]
    for path in candidates:
        if path.is_file():
            return path
    return DEFAULT_MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ONNX Runtime session once on application startup."""
    model_path = _resolve_model_path()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found at: {model_path}")

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    app.state.session = session
    app.state.input_name = session.get_inputs()[0].name
    yield


app = FastAPI(
    title="Industrial Pressure Anomaly Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Basic liveness endpoint for container and CI health checks."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Run ONNX inference on rolling pressure features and return anomaly status."""
    session = getattr(app.state, "session", None)
    if session is None:
        raise HTTPException(status_code=503, detail="Model session is not loaded.")

    # Feature order must match training: [roll_mean, roll_std, roll_min, roll_max, is_sensor_fault]
    features = np.array(
        [
            [
                payload.roll_mean,
                payload.roll_std,
                payload.roll_min,
                payload.roll_max,
                float(payload.is_sensor_fault),
            ]
        ],
        dtype=np.float32,
    )

    outputs = session.run(None, {app.state.input_name: features})
    raw_label = int(np.asarray(outputs[0]).ravel()[0])
    anomaly_score = float(np.asarray(outputs[1]).ravel()[0])

    return PredictionResponse(
        is_anomaly=(raw_label == -1),
        prediction=raw_label,
        anomaly_score=anomaly_score,
    )
