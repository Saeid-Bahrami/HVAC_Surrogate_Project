"""
FastAPI CPU Inference Microservice for the 2D Fourier Neural Operator (FNO-2D) Surrogate.

Loads pre-trained FNO-2D weights from a pickle-free compressed NumPy archive (.npz)
into RAM during application lifespan startup and serves steady-state coupled
fluid-thermal field predictions (Vx, Vy, T) on a 64x64 grid via POST /predict.
"""

from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, Field
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fno_inference_service")


# =============================================================================
# 1. CONFIGURATION & SCALING CONSTANTS
# =============================================================================


@dataclass(frozen=True)
class FNOConfig:
    """Immutable FNO-2D architecture, deployment, and normalization configuration."""

    # Model architecture (strictly synchronized with weights_real_v2.npz)
    in_channels: int = 2          # Inlet boundary channels: [Vx, T]
    out_channels: int = 3         # Output fields: [Velocity_X, Velocity_Y, Temperature]
    n_modes: Tuple[int, int] = (16, 16)
    hidden_channels: int = 64
    factorization: Optional[str] = None
    norm: Optional[str] = None

    # Runtime target and weight paths
    device: str = "cpu"
    weights_path_npz: str = "weights_real_v2.npz"
    weights_path_pth: str = "weights_real_v2.pth"  # Optional fallback archive

    # Forward Min-Max scaling constants (matched to trained weights)
    X_MIN: Tuple[float, float] = (0.0, 0.0)
    X_MAX: Tuple[float, float] = (2.997745990753174, 303.1484069824219)

    # Inverse Min-Max scaling constants pre-shaped for (1, 3, 1, 1) broadcasting
    Y_MIN: torch.Tensor = torch.tensor(
        [-0.8491503000259399, -3.465104103088379, 288.1639404296875],
        dtype=torch.float32,
        device="cpu",
    ).view(1, 3, 1, 1)
    Y_MAX: torch.Tensor = torch.tensor(
        [3.000093936920166, 1.088096022605896, 310.1499938964844],
        dtype=torch.float32,
        device="cpu",
    ).view(1, 3, 1, 1)


# =============================================================================
# 2. MODEL INITIALIZATION & PICKLE-FREE WEIGHT LOADING
# =============================================================================


def load_fno_model(config: FNOConfig) -> torch.nn.Module:
    """
    Instantiates the FNO-2D model and loads weights safely from a pickle-free
    compressed NumPy archive (.npz), with an optional .pth fallback.

    Args:
        config: Frozen FNOConfig instance.

    Returns:
        torch.nn.Module: Evaluation-ready FNO-2D model cached on the target device.
    """
    logger.info("Initializing FNO-2D architecture on %s...", config.device)

    try:
        from neuralop.models import FNO
    except ImportError as exc:
        logger.critical("Library 'neuraloperator' is not installed or incompatible.")
        raise RuntimeError("neuraloperator package missing.") from exc

    model = FNO(
        n_modes=config.n_modes,
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        hidden_channels=config.hidden_channels,
        factorization=config.factorization,
        norm=config.norm,
    ).to(config.device)

    npz_path = config.weights_path_npz
    pth_path = config.weights_path_pth

    if os.path.exists(npz_path):
        logger.info("Loading weights from compressed NumPy archive: '%s'", npz_path)
        try:
            with np.load(npz_path, allow_pickle=False) as npz_file:
                state_dict: Dict[str, Any] = {}
                for key in npz_file.files:
                    arr = npz_file[key]
                    if not arr.flags["C_CONTIGUOUS"]:
                        arr = np.ascontiguousarray(arr)
                    state_dict[key] = torch.from_numpy(arr)

            missing_keys, unexpected_keys = model.load_state_dict(
                state_dict, strict=False
            )
            if missing_keys:
                logger.warning("Missing keys during NPZ loading: %s", missing_keys)
            if unexpected_keys:
                logger.warning(
                    "Unexpected keys during NPZ loading: %s", unexpected_keys
                )

            logger.info("Successfully loaded weights from NPZ.")

        except Exception as exc:
            logger.error("Failed to load NPZ file: %s. Attempting fallback...", exc)
            _fallback_load_pth(model, pth_path, config.device)

    elif os.path.exists(pth_path):
        logger.info(
            "NPZ file not found. Loading from fallback PyTorch file: '%s'", pth_path
        )
        _fallback_load_pth(model, pth_path, config.device)
    else:
        raise FileNotFoundError(
            f"No valid weights file found at '{npz_path}' or '{pth_path}'."
        )

    model.eval()
    logger.info("Model evaluation mode enabled. Ready for inference.")
    return model


def _fallback_load_pth(model: torch.nn.Module, pth_path: str, device: str) -> None:
    """Loads weights safely from a fallback .pth file using weights_only=True."""
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"Fallback weight file '{pth_path}' does not exist.")

    state_dict = torch.load(pth_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    logger.info("Successfully loaded weights from PTH fallback.")


# =============================================================================
# 3. REQUEST SCHEMA, PREPROCESSING & INFERENCE ENGINE
# =============================================================================


class SimulationRequest(BaseModel):
    """Validated parametric boundary-condition payload within the trained LHS envelope."""

    velocity: float = Field(
        ...,
        ge=0.5,
        le=3.0,
        description="Inlet velocity in m/s (valid physical range: 0.5 - 3.0)",
        json_schema_extra={"example": 1.5},
    )
    temperature: float = Field(
        ...,
        ge=288.15,
        le=303.15,
        description="Inlet temperature in Kelvin (valid physical range: 288.15 - 303.15)",
        json_schema_extra={"example": 295.15},
    )


def prepare_input_tensor(
    request: SimulationRequest,
    x_min: Tuple[float, float],
    x_max: Tuple[float, float],
    device: str = "cpu",
) -> torch.Tensor:
    """
    Applies forward Min-Max scaling and populates the left-wall inlet boundary slice
    on a (1, 2, 64, 64) tensor using vectorized indexing.

    Args:
        request: Validated SimulationRequest with inlet velocity and temperature.
        x_min: Per-channel minimum scaling bounds.
        x_max: Per-channel maximum scaling bounds.
        device: Target PyTorch device string.

    Returns:
        torch.Tensor: Scaled boundary-condition input tensor of shape (1, 2, 64, 64).
    """
    vel_scaled = (request.velocity - x_min[0]) / (x_max[0] - x_min[0])
    temp_scaled = (request.temperature - x_min[1]) / (x_max[1] - x_min[1])

    input_tensor = torch.zeros((1, 2, 64, 64), dtype=torch.float32, device=device)

    # Inject scaled boundary values along the left-wall inlet slice (y in [50, 58), x = 0)
    input_tensor[0, 0, 50:58, 0] = vel_scaled
    input_tensor[0, 1, 50:58, 0] = temp_scaled

    return input_tensor


@torch.inference_mode()
def run_inference(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    y_min: torch.Tensor,
    y_max: torch.Tensor,
) -> torch.Tensor:
    """
    Executes the FNO-2D forward pass without autograd overhead and applies
    broadcasted inverse Min-Max scaling to recover physical velocity and temperature fields.

    Args:
        model: Pre-loaded FNO-2D model in eval mode.
        input_tensor: Normalized input tensor of shape (1, 2, 64, 64).
        y_min: Per-channel lower physical bounds shaped (1, 3, 1, 1).
        y_max: Per-channel upper physical bounds shaped (1, 3, 1, 1).

    Returns:
        torch.Tensor: Physical output tensor of shape (1, 3, 64, 64) containing
        [Velocity_X, Velocity_Y, Temperature].
    """
    raw_output = model(input_tensor)

    y_min_t = y_min.to(device=raw_output.device, dtype=raw_output.dtype)
    y_max_t = y_max.to(device=raw_output.device, dtype=raw_output.dtype)

    output_physical = raw_output * (y_max_t - y_min_t) + y_min_t
    return output_physical


# =============================================================================
# 4. FASTAPI LIFESPAN (WARM-INSTANCE RAM CACHING) & CORS
# =============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Pre-loads the FNO-2D model into RAM once during container startup so active
    instances serve inference requests without reloading weights per call.
    """
    logger.info("=== Starting up SciML/CFD FNO-2D Inference Service ===")
    config = FNOConfig()

    try:
        app.state.config = config
        app.state.model = load_fno_model(config)
        app.state.model_ready = True
        logger.info("=== Service is READY to accept inference requests ===")
    except Exception as exc:
        logger.critical("Fatal error during startup model initialization: %s", exc)
        app.state.model = None
        app.state.model_ready = False

    yield

    logger.info("=== Shutting down service. Releasing RAM resources ===")
    app.state.model = None
    app.state.model_ready = False


app = FastAPI(
    title="SciML / CFD FNO-2D Surrogate API",
    description="Coupled fluid-thermal surrogate inference service powered by a 2D Fourier Neural Operator.",
    version="1.0.0",
    lifespan=lifespan,
)

# Explicit origin allowlist for browser-based frontend evaluation
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://saeidbahrami.com",
        "https://www.saeidbahrami.com",
        "http://saeidbahrami.com",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)


# =============================================================================
# 5. API ENDPOINTS (HEALTH CHECK & INFERENCE)
# =============================================================================


@app.get("/", status_code=status.HTTP_200_OK, tags=["Health"])
@app.get("/health", status_code=status.HTTP_200_OK, tags=["Health"])
async def health_check() -> Dict[str, Any]:
    """Reports service readiness and RAM-cached FNO-2D model configuration."""
    model_ready = getattr(app.state, "model_ready", False)

    if not model_ready or app.state.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service degraded: FNO model is not loaded in RAM.",
        )

    config: FNOConfig = app.state.config
    return {
        "status": "healthy",
        "service": "SciML/CFD FNO-2D Fluid-Thermal Surrogate",
        "model_status": {
            "loaded_in_ram": True,
            "device": config.device,
            "in_channels": config.in_channels,
            "out_channels": config.out_channels,
            "n_modes": list(config.n_modes),
            "hidden_channels": config.hidden_channels,
        },
        "model_caching": "Warm-instance RAM caching (pre-loaded via FastAPI lifespan)",
    }


@app.post("/predict", status_code=status.HTTP_200_OK, tags=["Inference"])
async def predict(payload: SimulationRequest, request: Request) -> Dict[str, Any]:
    """
    Runs FNO-2D surrogate inference for the requested inlet velocity and temperature,
    returning physical [Velocity_X, Velocity_Y, Temperature] fields as a 3x64x64 JSON array.
    """
    if (
        not getattr(request.app.state, "model_ready", False)
        or request.app.state.model is None
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service degraded: FNO model is not loaded in RAM.",
        )

    start_time = time.perf_counter()

    try:
        config: FNOConfig = request.app.state.config
        model: torch.nn.Module = request.app.state.model

        input_tensor = prepare_input_tensor(
            request=payload,
            x_min=config.X_MIN,
            x_max=config.X_MAX,
            device=config.device,
        )

        output_physical = run_inference(
            model=model,
            input_tensor=input_tensor,
            y_min=config.Y_MIN,
            y_max=config.Y_MAX,
        )

        fields_list = output_physical.squeeze(0).cpu().numpy().tolist()
        execution_time_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(
            "Inference request processed in %.2f ms (v=%.2f, T=%.2f).",
            execution_time_ms,
            payload.velocity,
            payload.temperature,
        )

        return {
            "status": "success",
            "fields": fields_list,
            "channels": ["Velocity_X", "Velocity_Y", "Temperature"],
            "execution_time_ms": round(execution_time_ms, 2),
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Computation failed during FNO inference pipeline: %s", exc, exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Computation failed during FNO inference: {str(exc)}",
        )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
