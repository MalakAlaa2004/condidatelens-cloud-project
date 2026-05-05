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


def calculate_confidence(extracted_data: Dict[str, Any]) -> int:
    """Calculate a simple confidence score based on missing fields."""
    expected_fields = [
        "Name", "Email Address", "Location", "Companies worked at", 
        "Designation", "Degree", "College Name", "Graduation Year", 
        "Skills", "Years of Experience"
    ]
    missing = 0
    for field in expected_fields:
        val = extracted_data.get(field)
        if not val or val == "Not Found" or val == "Unknown":
            missing += 1
    
    # Base 100%, subtract 10% per missing/unknown field
    score = max(0, 100 - (missing * 10))
    return score


def route_and_save_data(extracted_data: Dict[str, Any]) -> int:
    """Route to ResumesDatabase (>80%) or ReviewQueue (<80%)."""
    confidence = calculate_confidence(extracted_data)
    
    if confidence >= 80:
        table_name = os.getenv("DYNAMO_TABLE", "candidatelens-artifacts-unique-suffix-resumes-db")
        status = "Auto-approved"
    else:
        table_name = os.getenv("REVIEW_TABLE", "candidatelens-artifacts-unique-suffix-review-queue")
        status = "Pending Review"

    try:
        import boto3
        import uuid
        from datetime import datetime
        
        region = os.getenv("AWS_REGION", "us-east-1")
        dynamodb = boto3.resource("dynamodb", region_name=region)
        table = dynamodb.Table(table_name)
        
        item = {
            "CandidateId": str(uuid.uuid4()),
            "Timestamp": datetime.utcnow().isoformat(),
            "Confidence": confidence,
            "Status": status,
            "Data": extracted_data
        }
        table.put_item(Item=item)
    except Exception:
        pass
        
    return confidence

def get_review_queue() -> list[Dict[str, Any]]:
    """Scan DynamoDB Review Queue for pending candidates."""
    table_name = os.getenv("REVIEW_TABLE", "candidatelens-artifacts-unique-suffix-review-queue")
    region = os.getenv("AWS_REGION", "us-east-1")
    try:
        import boto3
        dynamodb = boto3.resource("dynamodb", region_name=region)
        table = dynamodb.Table(table_name)
        response = table.scan()
        return response.get('Items', [])
    except Exception:
        return []

def approve_candidate(candidate_id: str, corrected_data: dict, reviewer: str) -> bool:
    """Move candidate from review queue to main DB with audit trail."""
    review_table_name = os.getenv("REVIEW_TABLE", "candidatelens-artifacts-unique-suffix-review-queue")
    main_table_name = os.getenv("DYNAMO_TABLE", "candidatelens-artifacts-unique-suffix-resumes-db")
    region = os.getenv("AWS_REGION", "us-east-1")
    try:
        import boto3
        from datetime import datetime
        dynamodb = boto3.resource("dynamodb", region_name=region)
        review_table = dynamodb.Table(review_table_name)
        main_table = dynamodb.Table(main_table_name)
        
        # Save to main DB with Audit Trail
        item = {
            "CandidateId": candidate_id,
            "Timestamp": datetime.utcnow().isoformat(),
            "Data": corrected_data,
            "audit_status": "Manually corrected",
            "reviewed_by": reviewer,
            "review_timestamp": datetime.utcnow().isoformat()
        }
        main_table.put_item(Item=item)
        
        # Delete from Review Queue
        review_table.delete_item(Key={"CandidateId": candidate_id})
        return True
    except Exception:
        return False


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
        out = []
        for item in items:
            data = item.get("Data", {})
            data["_id"] = item.get("CandidateId", "")
            data["_status"] = item.get("Status", "Auto-approved")
            data["_hiring_status"] = item.get("HiringStatus", "Pending")
            data["_audit"] = item.get("audit_status", "")
            out.append(data)
        return out
    except Exception:
        return []


def delete_candidate(candidate_id: str, is_queue: bool = False) -> bool:
    """Delete a candidate from either the main DB or the Review Queue."""
    table_env = "REVIEW_TABLE" if is_queue else "DYNAMO_TABLE"
    default_name = "candidatelens-artifacts-unique-suffix-review-queue" if is_queue else "candidatelens-artifacts-unique-suffix-resumes-db"
    table_name = os.getenv(table_env, default_name)
    region = os.getenv("AWS_REGION", "us-east-1")
    try:
        import boto3
        dynamodb = boto3.resource("dynamodb", region_name=region)
        table = dynamodb.Table(table_name)
        table.delete_item(Key={"CandidateId": candidate_id})
        return True
    except Exception:
        return False

def update_hiring_status(candidate_id: str, status: str) -> bool:
    """Update the HiringStatus of a candidate in the main DB."""
    table_name = os.getenv("DYNAMO_TABLE", "candidatelens-artifacts-unique-suffix-resumes-db")
    region = os.getenv("AWS_REGION", "us-east-1")
    try:
        import boto3
        dynamodb = boto3.resource("dynamodb", region_name=region)
        table = dynamodb.Table(table_name)
        table.update_item(
            Key={"CandidateId": candidate_id},
            UpdateExpression="SET HiringStatus = :s",
            ExpressionAttributeValues={":s": status}
        )
        return True
    except Exception:
        return False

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
    
    confidence = 0
    if result.get("is_valid", False):
        confidence = route_and_save_data(result.get("normalized", {}))
        
    result["latency_ms"] = latency_ms
    result["confidence_score"] = confidence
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
        confidence_score: int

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

    @app.get("/review_queue")
    def review_queue():
        return {"queue": get_review_queue()}

    class ApproveRequest(BaseModel):
        candidate_id: str
        corrected_data: dict
        reviewer: str = "admin"

    @app.post("/approve_review")
    def approve_review_endpoint(payload: ApproveRequest):
        success = approve_candidate(payload.candidate_id, payload.corrected_data, payload.reviewer)
        return {"success": success}

    class DeleteRequest(BaseModel):
        candidate_id: str
        is_queue: bool = False

    @app.post("/delete_candidate")
    def delete_candidate_endpoint(payload: DeleteRequest):
        success = delete_candidate(payload.candidate_id, payload.is_queue)
        return {"success": success}

    class UpdateHiringRequest(BaseModel):
        candidate_id: str
        status: str

    @app.post("/update_hiring_status")
    def update_hiring_status_endpoint(payload: UpdateHiringRequest):
        success = update_hiring_status(payload.candidate_id, payload.status)
        return {"success": success}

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

    @flask_app.get("/review_queue")
    def review_queue_flask():
        return jsonify({"queue": get_review_queue()})

    @flask_app.post("/approve_review")
    def approve_review_flask():
        payload = request.get_json(silent=True) or {}
        candidate_id = payload.get("candidate_id")
        corrected_data = payload.get("corrected_data")
        reviewer = payload.get("reviewer", "admin")
        
        if not candidate_id or not corrected_data:
            return jsonify({"error": "candidate_id and corrected_data are required"}), 400
            
        success = approve_candidate(candidate_id, corrected_data, reviewer)
        return jsonify({"success": success})

    @flask_app.post("/delete_candidate")
    def delete_candidate_flask():
        payload = request.get_json(silent=True) or {}
        candidate_id = payload.get("candidate_id")
        is_queue = payload.get("is_queue", False)
        if not candidate_id:
            return jsonify({"error": "candidate_id required"}), 400
        success = delete_candidate(candidate_id, is_queue)
        return jsonify({"success": success})

    @flask_app.post("/update_hiring_status")
    def update_hiring_status_flask():
        payload = request.get_json(silent=True) or {}
        candidate_id = payload.get("candidate_id")
        status = payload.get("status")
        if not candidate_id or not status:
            return jsonify({"error": "candidate_id and status required"}), 400
        success = update_hiring_status(candidate_id, status)
        return jsonify({"success": success})
