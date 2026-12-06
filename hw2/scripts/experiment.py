"""Измерения в отдельных процессах: качество, latency, RSS.

python scripts/experiment.py
python scripts/experiment.py --output results/rerun --rounds 4 --samples 150

Качество не используется для выбора настроек. У обоих вариантов одинаковые
runtime, потоки и входы. Измеряющий worker не импортирует PyTorch или tokenizer.
"""
import argparse
import csv
from datetime import datetime
import importlib.metadata
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from zoneinfo import ZoneInfo

import numpy as np
import psutil
from common import ROOT, INPUT_NAMES, LENGTHS, SEED, session, synthetic_inputs, sha256, write_json, read_json


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_worker(args):
    output = args.output
    process = psutil.Process()
    before_load = process.memory_info().rss
    start = time.perf_counter()
    model = session(args.variant, args.threads)
    load_seconds = time.perf_counter() - start
    after_load = process.memory_info().rss

    if args.worker == "quality":
        # Все массивы читаются до измерений; каждый пример B=1 без padding.
        with np.load(ROOT / "data/validation_inputs.npz") as archive:
            labels = archive["labels"].copy()
            inputs = [{k: archive[f"{i}_{k}"].copy() for k in INPUT_NAMES} for i in range(len(labels))]
        order = np.random.default_rng(SEED).permutation(len(labels))
        for i in range(args.warmup):
            model.run(None, inputs[order[i % len(order)]])
        logits = np.empty((len(labels), 2), dtype=np.float32)
        rows = []
        for index in order:
            start = time.perf_counter_ns()
            prediction = model.run(None, inputs[index])[0]
            elapsed = (time.perf_counter_ns() - start) / 1e6
            assert np.isfinite(prediction).all()
            logits[index] = prediction[0]
            rows.append({"index": int(index), "label": int(labels[index]),
                         "prediction": int(prediction.argmax(-1)[0]),
                         "length": inputs[index]["input_ids"].shape[1], "latency_ms": elapsed})
        np.save(output / f"logits_{args.variant}.npy", logits)
        write_csv(output / f"quality_{args.variant}.csv", rows)
        print(f"Quality {args.variant}: {(logits.argmax(-1) == labels).sum()}/{len(labels)}", flush=True)

    elif args.worker == "benchmark":
        rows = []
        # Один порядок длин на round у обоих вариантов; между round меняется.
        lengths = np.random.default_rng(SEED + args.round).permutation(LENGTHS)
        for length in lengths:
            inputs = synthetic_inputs(int(length))
            for i in range(args.warmup):
                model.run(None, inputs[i % len(inputs)])
            for i in range(args.samples):
                entry = inputs[i % len(inputs)]
                start = time.perf_counter_ns()
                model.run(None, entry)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                rows.append({"variant": args.variant, "round": args.round,
                             "length": int(length), "iteration": i, "latency_ms": elapsed})
            print(f"Benchmark {args.variant} round={args.round} S={length}: "
                  f"mean={np.mean([r['latency_ms'] for r in rows[-args.samples:]]):.2f} ms", flush=True)
        write_csv(output / f"latency_{args.variant}_{args.round}.csv", rows)

    elif args.worker == "memory":
        # RSS нельзя сравнивать в одном процессе после последовательной загрузки
        # моделей: allocator может оставить старые буферы. Здесь только одна модель.
        inputs = synthetic_inputs(256)
        for i in range(args.warmup):
            model.run(None, inputs[i % len(inputs)])
        warmed = process.memory_info().rss
        samples = [warmed]
        stop = threading.Event()

        def sample_rss():
            while not stop.wait(0.005):
                samples.append(process.memory_info().rss)

        monitor = threading.Thread(target=sample_rss, daemon=True)
        monitor.start()
        for i in range(50):
            model.run(None, inputs[i % len(inputs)])
        stop.set()
        monitor.join()
        samples.append(process.memory_info().rss)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS возвращает bytes, Linux — KiB.
        peak_bytes = int(peak if sys.platform == "darwin" else peak * 1024)
        result = {"variant": args.variant, "round": args.round, "length": 256,
                  "rss_before_load_bytes": before_load, "rss_after_load_bytes": after_load,
                  "rss_warmed_bytes": warmed, "rss_inference_sampled_peak_bytes": max(samples),
                  "process_lifetime_peak_rss_bytes": peak_bytes,
                  "rss_sample_period_ms": 5, "rss_samples": len(samples),
                  "session_creation_seconds": load_seconds,
                  "providers": model.get_providers()}
        write_json(output / f"memory_{args.variant}_{args.round}.json", result)
        print(f"Memory {args.variant}: warmed RSS={warmed / 2**20:.1f} MiB", flush=True)


def command_output(command):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    # Не допускаем незаметной подмены checkpoint или данных между подготовкой
    # и измерениями. Большие файлы хешируются до запуска таймеров.
    provenance = read_json(ROOT / "sources/provenance.json")
    for name in ("models/bert_fp32.onnx", "models/bert_int8.onnx",
                 "data/validation.json", "data/validation_inputs.npz"):
        assert sha256(ROOT / name) == provenance["files"][name]["sha256"], name
    versions = {p: importlib.metadata.version(p) for p in
                ("torch", "transformers", "onnx", "onnxruntime", "numpy", "huggingface-hub", "pyarrow", "psutil")}
    environment = {
        "started_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "platform": platform.platform(), "macos": platform.mac_ver()[0],
        "machine": platform.machine(), "python": sys.version,
        "cpu": command_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
        "ram_bytes": psutil.virtual_memory().total, "packages": versions,
        "cpu_affinity": "not pinned; OS scheduler", "power_state": command_output(["pmset", "-g", "batt"]),
        "provider": "CPUExecutionProvider", "gpu_used": False,
        "intra_op_threads": args.threads, "inter_op_threads": 1,
        "execution_mode": "ORT_SEQUENTIAL", "graph_optimization": "ORT_ENABLE_ALL",
        "allow_spinning": False, "batch_size": 1,
        "lengths": list(LENGTHS), "samples_per_round_per_length": args.samples,
        "rounds": args.rounds, "warmup_per_length": args.warmup, "seed": SEED,
        "quality_order": "seeded shuffle, identical for both variants",
        "benchmark_variant_order": [(["fp32", "int8"] if i % 2 == 0 else ["int8", "fp32"]) for i in range(args.rounds)],
        "timer": "perf_counter_ns; synchronous session.run only",
        "memory_protocol": "three fresh processes per variant; S=256; 50 requests after warmup; 5 ms RSS sampling",
        "script_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "scripts").glob("*.py"))},
    }
    write_json(args.output / "environment.json", environment)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (args.output / "requirements-lock.txt").write_text(freeze)

    def worker(mode, variant, round_id=0):
        command = [sys.executable, str(__file__), "--worker", mode, "--variant", variant,
                   "--round", str(round_id), "--threads", str(args.threads),
                   "--samples", str(args.samples), "--warmup", str(args.warmup),
                   "--output", str(args.output)]
        # Строго последовательно: параллельные workers исказили бы измерения CPU.
        subprocess.run(command, check=True, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})

    for variant in ("fp32", "int8"):
        worker("quality", variant)
    for round_id in range(args.rounds):
        variants = ("fp32", "int8") if round_id % 2 == 0 else ("int8", "fp32")
        for variant in variants:
            worker("benchmark", variant, round_id)
    for round_id in range(3):
        for variant in ("fp32", "int8"):
            worker("memory", variant, round_id)
    environment["finished_at"] = datetime.now(ZoneInfo("Europe/Moscow")).isoformat()
    write_json(args.output / "environment.json", environment)
    print("All measurements completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=__import__("pathlib").Path, default=ROOT / "results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--worker", choices=("quality", "benchmark", "memory"))
    parser.add_argument("--variant", choices=("fp32", "int8"))
    parser.add_argument("--round", type=int, default=0)
    args = parser.parse_args()
    if min(args.threads, args.rounds, args.samples, args.warmup) < 1:
        parser.error("threads, rounds, samples and warmup must be positive")
    args.output = args.output.resolve()
    if args.worker:
        if not args.variant:
            parser.error("--worker requires --variant")
        run_worker(args)
    else:
        main(args)
