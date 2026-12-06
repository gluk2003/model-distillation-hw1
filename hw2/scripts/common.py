"""Общие настройки. Все пути определяются относительно hw2, а не текущей папки."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "textattack/bert-base-uncased-SST-2"
MODEL_REVISION = "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2"
DATASET_ID = "stanfordnlp/sst2"
DATASET_REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
SEED = 20261207
LENGTHS = (32, 64, 128, 256)
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def session(variant, threads=4):
    # Импорт локальный: измеряющий процесс не загружает PyTorch/Transformers.
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Не тратим CPU на spin-wait между запросами. Настройка общая для вариантов.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(ROOT / "models" / f"bert_{variant}.onnx"), options,
        providers=["CPUExecutionProvider"],
    )


def synthetic_inputs(length, count=16):
    """Воспроизводимые формы B=1; все позиции полезные, без padding.

    Это только нагрузочный тест. Случайные токены не используются для качества.
    Разные значения предотвращают измерение одного постоянного входа.
    """
    import numpy as np
    rng = np.random.default_rng(SEED + length)
    result = []
    for _ in range(count):
        ids = rng.integers(999, 30522, size=(1, length), dtype=np.int64)
        ids[0, 0], ids[0, -1] = 101, 102
        result.append(dict(zip(INPUT_NAMES, (ids, np.ones_like(ids), np.zeros_like(ids)))))
    return result
