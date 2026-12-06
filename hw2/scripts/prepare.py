"""Скачать зафиксированные источники, экспортировать BERT и применить dynamic PTQ.

Не обучает модель и не использует validation для настройки квантизации.
Запуск: python scripts/prepare.py
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from collections import Counter
import time
import numpy as np
import onnx
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from common import (ROOT, MODEL_ID, MODEL_REVISION, DATASET_ID, DATASET_REVISION,
                    INPUT_NAMES, SEED, session, sha256, write_json)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for name in ("models", "data", "sources", "results"):
        (ROOT / name).mkdir(exist_ok=True)

    # 1. Не берем main: ровно тот checkpoint, который разобран в ДЗ №1.
    print("Downloading pinned model and tokenizer", flush=True)
    model_dir = snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, local_dir=ROOT / "models" / "source",
        allow_patterns=["config.json", "pytorch_model.bin", "vocab.txt",
                        "tokenizer_config.json", "special_tokens_map.json"],
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="eager",
    ).cpu().eval()
    parameter_count = sum(p.numel() for p in model.parameters())
    assert parameter_count == 109483778, parameter_count
    linear_modules = [name for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    assert len(linear_modules) == 74

    # 2. Validation целиком для итоговой оценки. Первые 32 train-примера нужны
    # только для проверки FP32-экспорта, не для обучения/калибровки/выбора метода.
    source_files = {}
    splits = {}
    for split in ("train", "validation"):
        filename = f"data/{split}-00000-of-00001.parquet"
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset", revision=DATASET_REVISION)
        source_files[filename] = sha256(__import__("pathlib").Path(path))
        rows = pq.read_table(path).to_pylist()
        splits[split] = rows[:32] if split == "train" else rows
    assert len(splits["validation"]) == 872
    write_json(ROOT / "data" / "validation.json", splits["validation"])
    write_json(ROOT / "data" / "export_check_train.json", splits["train"])

    # Сохраняем уже токенизированные входы: в таймер forward не входит tokenizer.
    arrays = {}
    lengths = []
    for i, row in enumerate(splits["validation"]):
        inputs = tokenizer(row["sentence"], return_tensors="np", truncation=False)
        length = inputs["input_ids"].shape[1]
        if length > 256:
            raise ValueError(f"Input {i}: {length} tokens exceeds the HW1 service contract")
        lengths.append(length)
        for name in INPUT_NAMES:
            arrays[f"{i}_{name}"] = inputs[name].astype(np.int64)
    arrays["labels"] = np.array([r["label"] for r in splits["validation"]], dtype=np.int64)
    np.savez_compressed(ROOT / "data" / "validation_inputs.npz", **arrays)

    # 3. Явная обертка исключает неоднозначность порядка дополнительных аргументов
    # Hugging Face и возвращает только logits. Dynamic axes позволяют менять B,S.
    class LogitsOnly(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.base(input_ids=input_ids, attention_mask=attention_mask,
                             token_type_ids=token_type_ids, return_dict=False)[0]

    wrapper = LogitsOnly(model).eval()
    dummy = tokenizer("This is a good movie.", return_tensors="pt")
    raw_path = ROOT / "models" / "bert_export.onnx"
    print("Exporting FP32 to ONNX opset 17", flush=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapper, tuple(dummy[k] for k in INPUT_NAMES), str(raw_path),
            input_names=list(INPUT_NAMES), output_names=["logits"],
            dynamic_axes={**{k: {0: "batch", 1: "sequence"} for k in INPUT_NAMES},
                          "logits": {0: "batch"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )

    # ONNX shape inference выполняется до квантизации. Symbolic inference в ORT
    # 1.20.1 не завершает этот граф с dynamic axes, поэтому явно выключен.
    # Fusion откладываем до создания runtime-сессии, чтобы 72 encoder MatMul
    # оставались видимы quantizer. Формы проверяются реальными forward ниже.
    fp32 = ROOT / "models" / "bert_fp32.onnx"
    quant_pre_process(str(raw_path), str(fp32), skip_optimization=True,
                      skip_symbolic_shape=True, skip_onnx_shape=False)
    onnx.checker.check_model(str(fp32))

    # 4. Сначала проверяем, что экспорт не изменил baseline. Тестируем реальные
    # тексты и все нагрузочные формы, включая padding; допуска не подбираем.
    ort_model = session("fp32")
    errors = []
    checks = []
    for row in splits["train"]:
        checks.append(tokenizer(row["sentence"], return_tensors="np"))
    for length in (32, 64, 128, 256):
        checks.append(tokenizer("This movie is surprisingly good.", padding="max_length",
                                max_length=length, return_tensors="np"))
    for inputs in checks:
        inputs = {k: inputs[k].astype(np.int64) for k in INPUT_NAMES}
        with torch.inference_mode():
            expected = wrapper(*(torch.from_numpy(inputs[k]) for k in INPUT_NAMES)).numpy()
        actual = ort_model.run(None, inputs)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)
        assert np.array_equal(actual.argmax(-1), expected.argmax(-1))
        errors.append(float(np.max(np.abs(actual - expected))))
    del ort_model
    print(f"FP32 export parity passed: {len(checks)} inputs, max |delta|={max(errors):.8f}", flush=True)

    # 5. Dynamic post-training quantization. Только MatMul с постоянными весами:
    # 12 * (Q,K,V,attention output,FFN1,FFN2) = 72. Pooler/head намеренно
    # остаются FP32. Embeddings и нормализации тоже FP32. Список узлов задается
    # явно: quantizer может преобразовать Gemm головы в MatMul автоматически.
    # Веса: symmetric signed INT8 per output channel; активации: dynamic UINT8
    # per tensor. Ни calibration data, ни optimizer/epochs здесь не нужны.
    int8 = ROOT / "models" / "bert_int8.onnx"
    baseline_graph = onnx.load(str(fp32))
    initializer_names = {x.name for x in baseline_graph.graph.initializer}
    selected_nodes = [n.name for n in baseline_graph.graph.node
                      if n.op_type == "MatMul" and "/encoder/" in n.name
                      and n.input[1] in initializer_names]
    assert len(selected_nodes) == 72, selected_nodes
    del baseline_graph
    start = time.perf_counter()
    quantize_dynamic(
        str(fp32), str(int8), op_types_to_quantize=["MatMul"],
        per_channel=True, reduce_range=False, weight_type=QuantType.QInt8,
        nodes_to_quantize=selected_nodes,
        extra_options={"MatMulConstBOnly": True, "WeightSymmetric": True},
    )
    conversion_seconds = time.perf_counter() - start
    onnx.checker.check_model(str(int8))
    graph = onnx.load(str(int8))
    counts = dict(Counter(node.op_type for node in graph.graph.node))
    assert counts.get("MatMulInteger", 0) == 72, counts
    qweights = [t for t in graph.graph.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2]
    assert len(qweights) == 72
    # QK^T, AV, pooler и classifier остаются float32 (Gemm может стать MatMul).
    assert counts.get("MatMul", 0) + counts.get("Gemm", 0) == 26
    metadata = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "source_dataset_sha256": source_files,
        "seed": SEED, "parameters": parameter_count, "linear_modules": linear_modules,
        "quantized_weight_elements": sum(int(np.prod(t.dims)) for t in qweights),
        "quantized_node_names": selected_nodes,
        "quantization": {"method": "dynamic PTQ", "weight_type": "QInt8",
                         "activation_type": "QUInt8", "per_channel": True,
                         "reduce_range": False, "MatMulConstBOnly": True,
                         "WeightSymmetric": True, "calibration": None,
                         "training": False, "conversion_seconds": conversion_seconds},
        "onnx_opset": 17, "int8_graph_operators": counts,
        "preprocessing": {"onnx_shape_inference": True, "symbolic_shape_inference": False,
                          "offline_graph_optimization": False},
        "export_parity": {"checks": len(checks), "atol": 1e-4, "rtol": 1e-3,
                          "max_abs_logit_error": max(errors), "prediction_agreement": 1.0},
        "validation": {"n": len(lengths), "class_counts": dict(Counter(str(x) for x in arrays["labels"])),
                       "min_length": min(lengths), "median_length": float(np.median(lengths)),
                       "p95_length": float(np.percentile(lengths, 95)), "max_length": max(lengths),
                       "truncated": 0},
        "files": {},
    }
    for path in [fp32, int8, ROOT / "models/source/pytorch_model.bin",
                 ROOT / "models/source/config.json", ROOT / "models/source/vocab.txt",
                 ROOT / "data/validation.json", ROOT / "data/validation_inputs.npz"]:
        metadata["files"][str(path.relative_to(ROOT))] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    write_json(ROOT / "sources" / "provenance.json", metadata)
    # Точные настройки и tokenizer включены в models/source; config также мал и
    # сохраняется в отслеживаемой папке, чтобы архитектура была видна без загрузки.
    (ROOT / "sources" / "bert_config.json").write_text((ROOT / "models/source/config.json").read_text())
    print("Prepared FP32 and INT8 models; provenance saved", flush=True)


if __name__ == "__main__":
    main()
