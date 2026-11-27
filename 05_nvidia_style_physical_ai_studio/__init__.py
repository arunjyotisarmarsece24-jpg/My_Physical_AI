"""
NVIDIA-Style Physical AI Vision-Sim Studio (Pure Software, Zero Hardware).

Real-time OpenCV perception, optical-flow camera ego-motion coupling,
3D articulated robot & rigid-body physics digital twin, PyTorch neural policy,
and browser-based Online Studio compatible with both local PC and Google Colab GPU.
"""

from .vision_perception import OpenCVPerceptionEngine, PerceptionState, SyntheticCameraFeed
from .physics_twin import PhysicalAITwin, RigidBodyBox
from .neural_policy import EmbodiedPolicyManager, get_compute_device

__all__ = [
    "OpenCVPerceptionEngine",
    "PerceptionState",
    "SyntheticCameraFeed",
    "PhysicalAITwin",
    "RigidBodyBox",
    "EmbodiedPolicyManager",
    "get_compute_device",
]
