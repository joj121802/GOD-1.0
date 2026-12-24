"""Nexus 1.0 model components used by the GOD Android application."""

from .config import TransformerConfig
from .transformer import NexusTransformer

# Compatibility alias for code written before the model received its name.
GODTransformer = NexusTransformer

__all__ = ["TransformerConfig", "NexusTransformer", "GODTransformer"]
