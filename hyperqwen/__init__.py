"""HyperQwen — Hardware-aware high-speed inference framework for Qwen4-35B-A3B."""

__version__ = "1.0.0"

from .gguf_inspector import ModelInspection, discover_qwen4_models, inspect_gguf
from .hardware import HardwareSnapshot, snapshot_hardware
from .planner import ExecutionPlan, ProfileName, build_execution_plan
from .engine import HyperQwenEngine

__all__ = [
    "__version__",
    "ModelInspection",
    "HardwareSnapshot",
    "ExecutionPlan",
    "ProfileName",
    "HyperQwenEngine",
    "discover_qwen4_models",
    "inspect_gguf",
    "snapshot_hardware",
    "build_execution_plan",
]
