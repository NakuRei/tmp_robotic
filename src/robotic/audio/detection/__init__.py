"""Detection utilities for reference-available robotic segment analysis."""

from .reference_segment import (
    DetectionMetrics,
    FrameCorrelationScore,
    ReferenceSegmentDetectionConfig,
    ReferenceSegmentDetectionResult,
    ReferenceSegmentDetector,
    compute_detection_metrics,
)

__all__ = [
    "DetectionMetrics",
    "FrameCorrelationScore",
    "ReferenceSegmentDetectionConfig",
    "ReferenceSegmentDetectionResult",
    "ReferenceSegmentDetector",
    "compute_detection_metrics",
]
