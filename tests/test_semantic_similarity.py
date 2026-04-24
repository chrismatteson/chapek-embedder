import numpy as np
import pytest
from importlib import resources

from chapek_embedder import embed


def _model_available() -> bool:
    try:
        model_file = resources.files("chapek_embedder").joinpath("_model", "model.onnx")
        return model_file.is_file()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _model_available(),
    reason="Model files not present; run python scripts/download_model.py before testing.",
)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_semantic_sanity():
    a = embed("kubernetes operators")[0]
    b = embed("k8s custom resources")[0]
    c = embed("how to bake sourdough")[0]

    assert cosine_similarity(a, b) > 0.6
    assert cosine_similarity(a, c) < 0.4
