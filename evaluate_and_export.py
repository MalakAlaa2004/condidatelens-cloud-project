"""Evaluate the existing adapter and export benchmark metrics.

Usage:
python evaluate_and_export.py --dataset "Entity Recognition in Resumes.json" --max-samples 25 --output-dir outputs/eval_run
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from resume_parser.config import ENTITY_KEYS
from resume_parser.metrics import aggregate_metrics, compute_entity_metrics, export_metrics
from resume_parser.model import ResumeModel
from resume_parser.parser import parse_resume


def extract_entity_text(content: str, point: Dict[str, Any]) -> str:
    start, end = point.get("start", 0), point.get("end", 0)
    text = str(point.get("text", "")).strip()
    if text:
        return text
    return content[start : end + 1].strip()


def split_skills(text: str) -> List[str]:
    text = re.sub(
        r"(Technical Skills|Non[\s-]*Technical Skills|Skills|SKILLS|Programming languages?|Languages|Tools|Technologies|Frameworks|Software)\s*[:.]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\([^)]*(?:year|month|yr|mo)[^)]*\)", "", text, flags=re.IGNORECASE)
    values = [s.strip(" \t\r\n-") for s in re.split(r"[\u2022\n,;|]", text)]
    values = [v for v in values if v and len(v) < 100]

    deduped, seen = [], set()
    for v in values:
        key = v.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(v)
    return deduped


def build_target_json(content: str, annotations: List[Dict[str, Any]]) -> Dict[str, Any]:
    entities: Dict[str, List[str]] = defaultdict(list)
    for ann in annotations:
        labels = ann.get("label", [])
        for label in labels:
            if label in ("UNKNOWN", ""):
                continue
            for point in ann.get("points", []):
                text = extract_entity_text(content, point)
                if text:
                    entities[label].append(text)

    output: Dict[str, Any] = {}
    for key in ENTITY_KEYS:
        values = entities.get(key, [])
        if not values:
            output[key] = None
            continue

        if key == "Skills":
            merged = []
            for value in values:
                merged.extend(split_skills(value))
            output[key] = merged or None
        elif key in {"Name", "Email Address", "Location", "Years of Experience"}:
            output[key] = values[0]
        else:
            deduped, seen = [], set()
            for value in values:
                tag = value.lower()
                if tag not in seen:
                    seen.add(tag)
                    deduped.append(value)
            output[key] = deduped
    return output


def load_dataset(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--max-samples", type=int, default=25)
    parser.add_argument("--output-dir", default="outputs/eval_run")
    args = parser.parse_args()

    data = load_dataset(args.dataset)[: args.max_samples]
    model = ResumeModel()
    model.load()

    sample_metrics = []
    valid_count = 0

    for i, row in enumerate(data, start=1):
        print(f"Evaluating {i}/{len(data)}", end="\r")
        gold = build_target_json(row["content"], row.get("annotation", []))
        pred = parse_resume(model, row["content"])
        if pred["is_valid"]:
            valid_count += 1
        sample_metrics.append(compute_entity_metrics(pred["normalized"], gold))

    print()
    aggregated = aggregate_metrics(sample_metrics)
    json_validity_rate = valid_count / len(data) if data else 0.0

    run_meta = {
        "samples": len(data),
        "dataset": args.dataset,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }

    export_metrics(args.output_dir, aggregated, json_validity_rate, run_meta)
    print(f"Done. Metrics written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
