from __future__ import annotations

import numpy as np
import onnxruntime
from importlib import resources
from tokenizers import Tokenizer
from typing import Iterable, Sequence, Union

MODEL_VERSION = "bge-small-en-v1.5-cls"

_SESSION: onnxruntime.InferenceSession | None = None
_TOKENIZER: Tokenizer | None = None

# The Cloudflare Workers AI reference uses pooling="cls" for @cf/baai/bge-small-en-v1.5.
# This package intentionally uses CLS pooling on the first token of the last hidden state
# and L2-normalizes after pooling to remain compatible with Cloudflare's semantics.
# See: https://developers.cloudflare.com/workers/ai/models/#cfbaai-bge-small-en-v15


def _load_tokenizer() -> Tokenizer:
    tokenizer_resource = resources.files(__package__).joinpath("_model", "tokenizer.json")
    with resources.as_file(tokenizer_resource) as tokenizer_path:
        return Tokenizer.from_file(str(tokenizer_path))


def _load_session() -> onnxruntime.InferenceSession:
    model_resource = resources.files(__package__).joinpath("_model", "model.onnx")
    with resources.as_file(model_resource) as model_path:
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        return onnxruntime.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )


def _ensure_loaded() -> tuple[onnxruntime.InferenceSession, Tokenizer]:
    global _SESSION, _TOKENIZER
    if _SESSION is None or _TOKENIZER is None:
        _TOKENIZER = _load_tokenizer()
        _SESSION = _load_session()
    return _SESSION, _TOKENIZER


def _build_inputs(session: onnxruntime.InferenceSession, tokenizer: Tokenizer, texts: Sequence[str]) -> dict[str, np.ndarray]:
    encodings = tokenizer.encode_batch(
        list(texts),
        add_special_tokens=True,
        truncation=True,
        max_length=512,
    )

    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0

    max_seq_len = max(len(enc.ids) for enc in encodings)
    input_ids = np.full((len(encodings), max_seq_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((len(encodings), max_seq_len), dtype=np.int64)

    for i, enc in enumerate(encodings):
        seq_len = len(enc.ids)
        input_ids[i, :seq_len] = np.array(enc.ids, dtype=np.int64)
        attention_mask[i, :seq_len] = np.array(enc.attention_mask, dtype=np.int64)

    inputs: dict[str, np.ndarray] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    for input_meta in session.get_inputs():
        if input_meta.name == "token_type_ids" and "token_type_ids" not in inputs:
            inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
            break

    return inputs


def _cls_pool(last_hidden_state: np.ndarray) -> np.ndarray:
    return last_hidden_state[:, 0, :]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


def embed(texts: Union[str, Sequence[str]]) -> np.ndarray:
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, (list, tuple)):
        raise TypeError("embed() expects a string or a list of strings")
    if any(not isinstance(item, str) for item in texts):
        raise TypeError("embed() expects text inputs as strings")

    session, tokenizer = _ensure_loaded()
    if len(texts) == 0:
        return np.zeros((0, 384), dtype=np.float32)
    inputs = _build_inputs(session, tokenizer, texts)
    outputs = session.run(None, inputs)
    if not outputs:
        raise RuntimeError("ONNX session produced no outputs")

    embeddings = outputs[0]
    if embeddings.ndim != 3:
        raise RuntimeError("Unexpected ONNX output shape; expected last_hidden_state")

    pooled = _cls_pool(np.asarray(embeddings, dtype=np.float32))
    return _l2_normalize(pooled)
