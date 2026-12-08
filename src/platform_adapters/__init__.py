"""Cross-platform capability detection and hardware abstraction adapters."""
from .detector import AcceleratorHook, NoOpAccelerator, PlatformCapabilities, detect_platform, get_accelerator

__all__ = [
    "AcceleratorHook",
    "NoOpAccelerator",
    "PlatformCapabilities",
    "detect_platform",
    "get_accelerator",
]
