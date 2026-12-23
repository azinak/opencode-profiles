"""opencode-profiles: manage OpenCode v2 configurations and profiles."""

from .models import ModelConfig, ProbeResult, Profile, ProviderConfig
from .storage import ProfileStore

__version__ = "0.1.0"

__all__ = [
    "ModelConfig",
    "ProbeResult",
    "Profile",
    "ProviderConfig",
    "ProfileStore",
    "__version__",
]
