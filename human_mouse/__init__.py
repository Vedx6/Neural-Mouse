from .mouse import MouseController
from .webcam_mouse import (
    WebcamMouseController,
    WebcamConfig,
    Gesture,
    GAMING_CONFIG,
    PRECISION_CONFIG,
    CASUAL_CONFIG
)

__version__ = "0.1.2"  # Updated for advanced webcam features
__all__ = [
    "MouseController",
    "WebcamMouseController",
    "WebcamConfig",
    "Gesture",
    "GAMING_CONFIG",
    "PRECISION_CONFIG",
    "CASUAL_CONFIG"
]
