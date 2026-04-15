"""Evaluation metrics and export helpers."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from resume_parser.config import ENTITY_KEYS


def _normalize_value(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, list):
        return {str(v).strip().lower() for v in value if str(v).strip()}
    text = str(value).strip().lower()
    return {text} if text else set()


def compute_entity_metrics(predicted: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}

    for key in ENTITY_KEYS:
        pred_set = _normalize_value(predicted.get(key))
        gold_set = _normalize_value(gold.get(key))

        if not pred_set and not gold_set:
            result[key] = {"precision": 1.0, "recall": 1.0, "f1": 1.0}
            continue

        if key == "Skills":
            tp, matched = 0, set()
            for p in pred_set:
                for g in gold_set:
                    if g not in matched and (p == g or p in g or g in p):
                        tp += 1
                        matched.add(g)
                        break
            fp = len(pred_set) - tp
            fn = len(gold_set) - tp
        else:
            tp = len(pred_set & gold_set)
            fp = len(pred_set - gold_set)
            fn = len(gold_set - pred_set)

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        result[key] = {"precision": precision, "recall": recall, "f1": f1}

    return result


def aggregate_metrics(per_sample: List[Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
    per_entity: Dict[str, Dict[str, float]] = {}
    for key in ENTITY_KEYS:
        per_entity[key] = {
            "precision": mean([sample[key]["precision"] for sample in per_sample]),
            "recall": mean([sample[key]["recall"] for sample in per_sample]),
            "f1": mean([sample[key]["f1"] for sample in per_sample]),
        }

    macro_f1 = mean([per_entity[k]["f1"] for k in ENTITY_KEYS])
    return {"per_entity": per_entity, "macro_f1": macro_f1}


def export_metrics(output_dir: str, aggregated: Dict[str, Any], json_validity_rate: float, run_meta: Dict[str, Any]) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_payload = {
        "macro_f1": aggregated["macro_f1"],
        "json_validity_rate": json_validity_rate,
        "run_meta": run_meta,
    }
    with open(out / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    with open(out / "metrics_per_entity.json", "w", encoding="utf-8") as f:
        json.dump(aggregated["per_entity"], f, indent=2)

    with open(out / "metrics_per_entity.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["entity", "precision", "recall", "f1"])
        for key, values in aggregated["per_entity"].items():
            writer.writerow([key, values["precision"], values["recall"], values["f1"]])
