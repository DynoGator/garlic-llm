"""Cross-platform capability detection and hardware abstraction adapters."""
from .detector import (
    AcceleratorHook,
    NoOpAccelerator,
    PlatformCapabilities,
    detect_platform,
    get_accelerator,
    normalize_arch,
    recommended_voice_threads,
)

__all__ = [
    "AcceleratorHook",
    "NoOpAccelerator",
    "PlatformCapabilities",
    "detect_platform",
    "get_accelerator",
    "normalize_arch",
    "recommended_voice_threads",
]
