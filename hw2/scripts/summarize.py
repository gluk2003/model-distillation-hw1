"""Пересчитать таблицы из сохраненных сырых измерений, без запуска модели."""
import argparse
import csv
from pathlib import Path
import numpy as np
from common import ROOT, LENGTHS, SEED, read_json, write_json


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def stats(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "mean_ms": float(np.mean(values)),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "sequential_requests_per_second": float(1000 / np.mean(values))}


def quality(labels, predictions):
    confusion = np.zeros((2, 2), dtype=int)
    for label, prediction in zip(labels, predictions):
        confusion[label, prediction] += 1
    f1 = []
    for c in range(2):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        f1.append(float(2 * tp / (2 * tp + fp + fn)))
    return {"accuracy": float(np.mean(labels == predictions)),
            "correct": int(np.sum(labels == predictions)), "n": len(labels),
            "macro_f1": float(np.mean(f1)), "f1_by_class": f1,
            "confusion_matrix_true_rows_predicted_columns": confusion.tolist()}


def main(output):
    environment = read_json(output / "environment.json")
    assert "finished_at" in environment, "Experiment did not finish"
    labels = np.array([r["label"] for r in read_json(ROOT / "data/validation.json")])
    logits = {v: np.load(output / f"logits_{v}.npy") for v in ("fp32", "int8")}
    assert all(x.shape == (872, 2) and np.isfinite(x).all() for x in logits.values())
    pred = {v: x.argmax(-1) for v, x in logits.items()}
    summary = {"quality": {}, "latency": {}, "memory": {}, "artifacts": {}, "speedup": {}}
    provenance = read_json(ROOT / "sources/provenance.json")
    for variant in ("fp32", "int8"):
        summary["quality"][variant] = quality(labels, pred[variant])
        real = rows(output / f"quality_{variant}.csv")
        assert sorted(int(r["index"]) for r in real) == list(range(872))
        for row in real:
            i = int(row["index"])
            assert int(row["label"]) == labels[i] and int(row["prediction"]) == pred[variant][i]
        summary["quality"][variant]["observed_real_text_forward"] = stats([float(r["latency_ms"]) for r in real])
        latency = []
        for round_id in range(environment["rounds"]):
            raw = rows(output / f"latency_{variant}_{round_id}.csv")
            assert len(raw) == len(LENGTHS) * environment["samples_per_round_per_length"]
            assert all(r["variant"] == variant and int(r["round"]) == round_id for r in raw)
            latency += raw
        summary["latency"][variant] = {}
        for length in LENGTHS:
            selected = [r for r in latency if int(r["length"]) == length]
            assert len(selected) == environment["rounds"] * environment["samples_per_round_per_length"]
            values = [float(r["latency_ms"]) for r in selected]
            assert min(values) > 0
            data = stats(values)
            data["round_means_ms"] = [float(np.mean([float(r["latency_ms"]) for r in selected
                                                    if int(r["round"]) == i])) for i in range(environment["rounds"])]
            data["round_p95_ms"] = [float(np.percentile([float(r["latency_ms"]) for r in selected
                                                       if int(r["round"]) == i], 95)) for i in range(environment["rounds"])]
            summary["latency"][variant][str(length)] = data
        memories = [read_json(output / f"memory_{variant}_{i}.json") for i in range(3)]
        memory = {}
        for key in ("rss_before_load_bytes", "rss_after_load_bytes", "rss_warmed_bytes",
                    "rss_inference_sampled_peak_bytes", "process_lifetime_peak_rss_bytes"):
            values = [m[key] / 2**20 for m in memories]
            memory[key.replace("_bytes", "_mib")] = {"median": float(np.median(values)),
                                                      "min": min(values), "max": max(values)}
        summary["memory"][variant] = memory
        file = provenance["files"][f"models/bert_{variant}.onnx"]
        summary["artifacts"][variant] = {**file, "mib": file["bytes"] / 2**20}

    # Парный bootstrap: единица ресемплинга — один и тот же пример для моделей.
    # Для среднего {-1,0,+1} multinomial по частотам точно эквивалентен выборке
    # индексов с возвращением, но не требует большой матрицы индексов.
    correct_fp32 = pred["fp32"] == labels
    correct_int8 = pred["int8"] == labels
    delta = correct_int8.astype(int) - correct_fp32.astype(int)
    counts = np.array([(delta == x).sum() for x in (-1, 0, 1)])
    draws = np.random.default_rng(SEED).multinomial(len(labels), counts / len(labels), size=20000)
    boot_pp = 100 * (draws[:, 2] - draws[:, 0]) / len(labels)
    ci = np.percentile(boot_pp, [2.5, 97.5]).tolist()
    delta_pp = float(100 * delta.mean())
    summary["paired_quality"] = {
        "delta_accuracy_percentage_points": delta_pp, "bootstrap_95_ci_pp": ci,
        "bootstrap_resamples": 20000, "seed": SEED,
        "prediction_agreement": float(np.mean(pred["fp32"] == pred["int8"])),
        "changed_predictions": int(np.sum(pred["fp32"] != pred["int8"])),
        "lost_correct": int(counts[0]), "gained_correct": int(counts[2]),
        "point_estimate_within_1pp_loss": delta_pp >= -1,
        "bootstrap_lower_bound_above_minus_1pp": ci[0] > -1,
        "max_abs_logit_difference": float(np.max(np.abs(logits["fp32"] - logits["int8"]))),
    }
    for length in LENGTHS:
        a = summary["latency"]["fp32"][str(length)]
        b = summary["latency"]["int8"][str(length)]
        summary["speedup"][str(length)] = {
            "ratio_of_mean_latency": a["mean_ms"] / b["mean_ms"],
            "round_ratios": [x / y for x, y in zip(a["round_means_ms"], b["round_means_ms"])],
        }
    summary["artifact_compression_ratio"] = summary["artifacts"]["fp32"]["bytes"] / summary["artifacts"]["int8"]["bytes"]
    write_json(output / "summary.json", summary)

    # Все численные таблицы генерируются, а не переписываются вручную.
    lines = ["# Результаты реального эксперимента", "",
             "Сводка построена `scripts/summarize.py` из CSV/JSON/NPY в этой папке.", "",
             "## Качество и размер", "",
             "| Вариант | Верно / всего | Accuracy, % | Macro-F1 | ONNX, MiB |",
             "|---|---:|---:|---:|---:|"]
    for variant in ("fp32", "int8"):
        q = summary["quality"][variant]
        lines.append(f"| {variant.upper()} | {q['correct']} / {q['n']} | {100*q['accuracy']:.3f} | {q['macro_f1']:.5f} | {summary['artifacts'][variant]['mib']:.3f} |")
    p = summary["paired_quality"]
    lines += ["", f"Δ accuracy (INT8 − FP32): **{delta_pp:+.3f} п.п.**, парный bootstrap 95% CI **[{ci[0]:+.3f}; {ci[1]:+.3f}] п.п.**.",
              f"Изменилось {p['changed_predictions']} ответов: потеряно {p['lost_correct']} правильных, исправлено {p['gained_correct']}. Согласие: {100*p['prediction_agreement']:.3f}%.", "",
              "## Прогретый forward, B=1, CPU, 4 intra-op потока", "",
              "Все значения задержки — миллисекунды; по 600 измерений для каждой формы и модели при стандартных параметрах.", "",
              "| S | FP32 mean | INT8 mean | FP32 p50 | INT8 p50 | FP32 p95 | INT8 p95 | Ускорение mean | FP32 req/s | INT8 req/s |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    latency_csv = []
    for length in LENGTHS:
        a = summary["latency"]["fp32"][str(length)]
        b = summary["latency"]["int8"][str(length)]
        speed = summary["speedup"][str(length)]["ratio_of_mean_latency"]
        lines.append(f"| {length} | {a['mean_ms']:.3f} | {b['mean_ms']:.3f} | {a['p50_ms']:.3f} | {b['p50_ms']:.3f} | {a['p95_ms']:.3f} | {b['p95_ms']:.3f} | {speed:.3f}× | {a['sequential_requests_per_second']:.2f} | {b['sequential_requests_per_second']:.2f} |")
        for variant in ("fp32", "int8"):
            latency_csv.append({"variant": variant, "length": length,
                                **{k: v for k, v in summary["latency"][variant][str(length)].items() if not isinstance(v, list)}})
    with (output / "latency_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=latency_csv[0].keys())
        writer.writeheader()
        writer.writerows(latency_csv)
    lines += ["", "req/s = 1000 / mean_ms: пропускная способность последовательного forward, без очереди и сетевого сервиса.", "",
              "## Разброс между четырьмя прогонами", "",
              "| S | FP32 средние по прогонам, мс | INT8 средние по прогонам, мс | Ускорения по прогонам |",
              "|---:|---|---|---|"]
    for length in LENGTHS:
        a = summary["latency"]["fp32"][str(length)]["round_means_ms"]
        b = summary["latency"]["int8"][str(length)]["round_means_ms"]
        speed = summary["speedup"][str(length)]["round_ratios"]
        lines.append(f"| {length} | {', '.join(f'{v:.3f}' for v in a)} | {', '.join(f'{v:.3f}' for v in b)} | {', '.join(f'{v:.3f}×' for v in speed)} |")
    lines += ["", "## Память процесса, S=256, MiB", "",
              "Медиана трёх новых процессов; в скобках min–max. Python и ONNX Runtime включены. PyTorch и токенизатор не загружались.", "",
              "| Вариант | RSS до загрузки | RSS после прогрева | Выборочный пик RSS инференса | Пик RSS за жизнь процесса |",
              "|---|---:|---:|---:|---:|"]
    for variant in ("fp32", "int8"):
        m = summary["memory"][variant]
        cells = []
        for key in ("rss_before_load_mib", "rss_warmed_mib", "rss_inference_sampled_peak_mib", "process_lifetime_peak_rss_mib"):
            v = m[key]
            cells.append(f"{v['median']:.1f} ({v['min']:.1f}–{v['max']:.1f})")
        lines.append(f"| {variant.upper()} | " + " | ".join(cells) + " |")
    lines += ["", "Выборочный пик может пропустить короткие всплески между опросами 5 мс. Пик за жизнь процесса включает создание сессии и отличается от памяти прогретого инференса.", ""]
    (output / "tables.md").write_text("\n".join(lines))
    print("Validated raw results; wrote summary.json, tables.md, latency_summary.csv")
    print(summary["paired_quality"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    main(parser.parse_args().output.resolve())
