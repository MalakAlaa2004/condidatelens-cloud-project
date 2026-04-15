"""Inference and response parsing logic."""
from __future__ import annotations

import json
import re
from typing import Any, Dict

import torch

from resume_parser.config import SYSTEM_PROMPT, USER_TEMPLATE
from resume_parser.model import ResumeModel
from resume_parser.schema import normalize_output, validate_output


def _extract_json_block(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}

    candidate = match.group(0)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        candidate = re.sub(r",\s*([\]}])", r"\1", candidate)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return {}


def _move_inputs(inputs: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in inputs.items()}


def parse_resume(model_bundle: ResumeModel, resume_text: str, max_new_tokens: int = 512) -> Dict[str, Any]:
    import os
    import requests

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(resume=resume_text)},
    ]

    # OPTION 8: PRE-TRAINED API FALLBACK (Bypasses 1GB RAM Limit)
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        # Use Hugging Face's Free Serverless GPU API
        api_url = f"https://api-inference.huggingface.co/models/{model_bundle.model_name}"
        headers = {
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json",
        }
        
        # We need a dummy tokenizer to apply the chat template if possible, 
        # or just format it manually for the API.
        prompt = f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n<|user|>\n{USER_TEMPLATE.format(resume=resume_text)}<|end|>\n<|assistant|>"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_new_tokens,
                "return_full_text": False,
                "temperature": 0.1
            }
        }
        
        response = requests.post(api_url, headers=headers, json=payload, timeout=60)
        if response.status_code == 200:
            output_text = response.json()[0]["generated_text"]
            extracted = _extract_json_block(output_text)
            normalized = normalize_output(extracted)
            is_valid, errors = validate_output(normalized)
            return {
                "raw_response": output_text,
                "raw_json": extracted,
                "normalized": normalized,
                "is_valid": is_valid,
                "validation_errors": errors,
            }

    # STANDARD LOCAL INFERENCE (Requires >4GB RAM)
    model_bundle.load()

    input_text = model_bundle.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = model_bundle.tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=1536,
    )

    if model_bundle.device in {"cpu", "mps"}:
        inputs = _move_inputs(inputs, model_bundle.device)
    else:
        inputs = _move_inputs(inputs, model_bundle.model.device)

    with torch.no_grad():
        outputs = model_bundle.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=model_bundle.tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1] :]
    raw_text = model_bundle.tokenizer.decode(generated, skip_special_tokens=True)

    raw_json = _extract_json_block(raw_text)
    normalized = normalize_output(raw_json)
    is_valid, errors = validate_output(normalized)

    return {
        "raw_response": raw_text,
        "raw_json": raw_json,
        "normalized": normalized,
        "is_valid": is_valid,
        "validation_errors": errors,
    }
