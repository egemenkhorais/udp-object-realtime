from src.concealment.gmc import GlobalMotionCompensator

__all__ = ["GlobalMotionCompensator"]

try:
    from src.concealment.dataset import VisDroneConcealmentDataset
    from src.concealment.dataset_v2 import VisDroneConcealmentDatasetV2
    from src.concealment.infer import DLConcealer
    from src.concealment.infer_v2 import DLConcealerV2
    from src.concealment.losses import MaskedConcealmentLoss, ssim_value
    from src.concealment.model import SpatioTemporalUNet
    from src.concealment.model_v2 import GatedNAFConcealer
    from src.concealment.perceptual import DetectionGuidedConcealmentLoss, YOLOFeatureExtractor

    __all__ += [
        "DLConcealer",
        "DLConcealerV2",
        "DetectionGuidedConcealmentLoss",
        "GatedNAFConcealer",
        "MaskedConcealmentLoss",
        "SpatioTemporalUNet",
        "VisDroneConcealmentDataset",
        "VisDroneConcealmentDatasetV2",
        "YOLOFeatureExtractor",
        "ssim_value",
    ]
except ImportError:  # pragma: no cover - allows non-torch environments to use GMC
    pass
