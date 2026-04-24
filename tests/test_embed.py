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


def test_embed_single_shape_dtype():
    out = embed("hello world")
    assert out.shape == (1, 384)
    assert out.dtype == np.float32


def test_embed_batch_shape():
    out = embed(["a", "b"])
    assert out.shape == (2, 384)
    assert out.dtype == np.float32


def test_norms_are_unit_length():
    out = embed(["hello world", "test string"])
    norms = np.linalg.norm(out, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_determinism():
    a = embed("repeatable text")
    b = embed("repeatable text")
    assert np.array_equal(a, b)


def test_batching_consistency():
    pair = embed(["a", "b"])
    first = embed("a")
    second = embed("b")
    stacked = np.vstack([first, second])
    assert np.allclose(pair, stacked, atol=1e-6)
