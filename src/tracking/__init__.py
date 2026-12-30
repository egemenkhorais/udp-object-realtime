from src.tracking.loss_aware_tracker import LossAwareUAVTracker

__all__ = ["LossAwareUAVTracker"]

try:
    from src.tracking.tracker import UAVTracker

    __all__.append("UAVTracker")
except ImportError:  # pragma: no cover - allows non-supervision environments to use LossAwareUAVTracker
    pass
