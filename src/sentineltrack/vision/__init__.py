"""Vision interfaces, YOLO11 detectors/pose, ONNX embedders, and async/sync worker."""

from sentineltrack.vision.async_worker import EmbeddingExecutor, EmbeddingStats
from sentineltrack.vision.detector import (
    ASSET_COCO_CLASSES,
    BAG_CLASSES,
    COCO_CLASSES,
    Detection,
    ObjectDetector,
    Yolo11OnnxDetector,
    create_object_detector,
)
from sentineltrack.vision.embedders import (
    DetectedFace,
    FallbackBodyReIDEmbedder,
    FallbackFaceEmbedder,
    OnnxBodyReIDEmbedder,
    OnnxImageEmbedder,
    ScrfdArcFaceEmbedder,
    VisualFallbackImageEmbedder,
    create_body_embedder,
    create_face_embedder,
    create_image_embedder,
)
from sentineltrack.vision.interfaces import (
    DEFAULT_EMBEDDING_DIM,
    BodyReIDEmbedder,
    FaceEmbedder,
    ImageEmbedder,
    ModelLoadError,
    normalize_embedding,
)
from sentineltrack.vision.pose import (
    PersonPose,
    PoseEstimator,
    Yolo11PoseOnnx,
    create_pose_estimator,
    should_run_pose,
)

__all__ = [
    "ASSET_COCO_CLASSES",
    "BAG_CLASSES",
    "COCO_CLASSES",
    "DEFAULT_EMBEDDING_DIM",
    "BodyReIDEmbedder",
    "DetectedFace",
    "Detection",
    "EmbeddingExecutor",
    "EmbeddingStats",
    "FaceEmbedder",
    "FallbackBodyReIDEmbedder",
    "FallbackFaceEmbedder",
    "ImageEmbedder",
    "ModelLoadError",
    "ObjectDetector",
    "OnnxBodyReIDEmbedder",
    "OnnxImageEmbedder",
    "PersonPose",
    "PoseEstimator",
    "ScrfdArcFaceEmbedder",
    "VisualFallbackImageEmbedder",
    "Yolo11OnnxDetector",
    "Yolo11PoseOnnx",
    "create_body_embedder",
    "create_face_embedder",
    "create_image_embedder",
    "create_object_detector",
    "create_pose_estimator",
    "normalize_embedding",
    "should_run_pose",
]
