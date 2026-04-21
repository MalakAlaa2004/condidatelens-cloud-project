"""Backend inference API with CloudWatch hooks.

This module prefers FastAPI when compatible, and falls back to Flask for
Python runtimes where FastAPI/Pydantic is unstable (e.g., some 3.14 builds).
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict

from resume_parser.model import ResumeModel
from resume_parser.parser import parse_resume


_model_bundle: ResumeModel | None = None


def get_model() -> ResumeModel:
    global _model_bundle
    if _model_bundle is None:
        _model_bundle = ResumeModel()
        _model_bundle.load()
    return _model_bundle


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def save_to_dynamodb(extracted_data: Dict[str, Any]) -> None:
    """Save extracted JSON to DynamoDB if enabled."""
    table_name = os.getenv("DYNAMO_TABLE", "candidatelens-artifacts-unique-suffix-resumes-db")
    if not table_name:
        return

    try:
        import boto3
        import uuid
        from datetime import datetime
    except Exception:
        return

    region = os.getenv("AWS_REGION", "us-east-1")
    try:
        dynamodb = boto3.resource("dynamodb", region_name=region)
        table = dynamodb.Table(table_name)
        
        # Prepare item
        item = {
            "CandidateId": str(uuid.uuid4()),
            "Timestamp": datetime.utcnow().isoformat(),
            "Data": extracted_data
        }
        
        table.put_item(Item=item)
    except Exception:
        # Silently fail persistence to keep API responsive
        return


def get_all_candidates() -> list[Dict[str, Any]]:
    """Scan DynamoDB and return all parsed candidates."""
    table_name = os.getenv("DYNAMO_TABLE", "candidatelens-artifacts-unique-suffix-resumes-db")
    region = os.getenv("AWS_REGION", "us-east-1")
    try:
        import boto3
        dynamodb = boto3.resource("dynamodb", region_name=region)
        table = dynamodb.Table(table_name)
        response = table.scan()
        items = response.get('Items', [])
        return [item["Data"] for item in items if "Data" in item]
    except Exception:
        return []


def push_cloudwatch_metrics(*, is_valid: bool, latency_ms: float) -> None:
    """Push lightweight inference metrics to CloudWatch if enabled.

    Environment variables:
    - ENABLE_CLOUDWATCH_METRICS=true|false
    - AWS_REGION=us-east-1
    - CLOUDWATCH_NAMESPACE=CandidateLens/Inference
    """
    if not _to_bool(os.getenv("ENABLE_CLOUDWATCH_METRICS"), default=False):
        return

    try:
        import boto3
    except Exception:
        return

    region = os.getenv("AWS_REGION", "us-east-1")
    namespace = os.getenv("CLOUDWATCH_NAMESPACE", "CandidateLens/Inference")

    try:
        cloudwatch = boto3.client("cloudwatch", region_name=region)
        cloudwatch.put_metric_data(
            Namespace=namespace,
            MetricData=[
                {
                    "MetricName": "RequestsCount",
                    "Value": 1.0,
                    "Unit": "Count",
                },
                {
                    "MetricName": "JSONValidityRate",
                    "Value": 1.0 if is_valid else 0.0,
                    "Unit": "None",
                },
                {
                    "MetricName": "LatencyMs",
                    "Value": float(latency_ms),
                    "Unit": "Milliseconds",
                },
            ],
        )
    except Exception:
        # Never fail inference because telemetry failed.
        return


def run_inference(resume_text: str, max_new_tokens: int = 512) -> Dict[str, Any]:
    start = time.perf_counter()
    model = get_model()
    result = parse_resume(model, resume_text, max_new_tokens=max_new_tokens)
    latency_ms = (time.perf_counter() - start) * 1000.0
    
    # Cloud Hooks
    push_cloudwatch_metrics(is_valid=result.get("is_valid", False), latency_ms=latency_ms)
    if result.get("is_valid", False):
        save_to_dynamodb(result.get("normalized", {}))
        
    result["latency_ms"] = latency_ms
    return result


FASTAPI_ENABLED = False
app = None
flask_app = None

try:
    from fastapi import FastAPI
    from pydantic import BaseModel, Field

    class ExtractRequest(BaseModel):
        resume_text: str = Field(..., min_length=1)
        max_new_tokens: int = Field(default=512, ge=64, le=1024)

    class ExtractResponse(BaseModel):
        raw_response: str
        raw_json: dict
        normalized: dict
        is_valid: bool
        validation_errors: list[str]
        latency_ms: float

    app = FastAPI(title="CandidateLens Inference API", version="1.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "framework": "fastapi"}

    @app.post("/extract", response_model=ExtractResponse)
    def extract(payload: ExtractRequest) -> ExtractResponse:
        result = run_inference(payload.resume_text, max_new_tokens=payload.max_new_tokens)
        return ExtractResponse(**result)

    @app.get("/candidates")
    def list_candidates():
        return {"candidates": get_all_candidates()}

    FASTAPI_ENABLED = True
except Exception:
    from flask import Flask, jsonify, request

    flask_app = Flask("candidate_lens_backend")

    @flask_app.get("/health")
    def health_flask():
        return jsonify({"status": "ok", "framework": "flask"})

    @flask_app.post("/extract")
    def extract_flask():
        payload = request.get_json(silent=True) or {}
        resume_text = str(payload.get("resume_text", "")).strip()
        if not resume_text:
            return jsonify({"error": "resume_text is required"}), 400

        max_new_tokens = payload.get("max_new_tokens", 512)
        try:
            max_new_tokens = int(max_new_tokens)
            if max_new_tokens < 64 or max_new_tokens > 1024:
                raise ValueError()
        except Exception:
            return jsonify({"error": "max_new_tokens must be an integer between 64 and 1024"}), 400

        result = run_inference(resume_text, max_new_tokens=max_new_tokens)
        return jsonify(result)

    @flask_app.get("/candidates")
    def list_candidates_flask():
        return jsonify({"candidates": get_all_candidates()})
