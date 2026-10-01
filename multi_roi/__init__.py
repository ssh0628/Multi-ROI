"""Shared-classifier Multi-ROI augmentation and decision fusion."""

from .views import ROIConfig, ViewSpec, generate_views, sample_training_view, single_view

__all__ = ["ROIConfig", "ViewSpec", "generate_views", "sample_training_view", "single_view"]
