"""Model loading utilities for base Phi model and LoRA adapter."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from resume_parser.config import ADAPTER_PATH, MODEL_NAME


@dataclass
class ResumeModel:
    """Container for tokenizer + model with lazy loading."""

    model_name: str = MODEL_NAME
    adapter_path: str = ADAPTER_PATH

    def __post_init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.device = None

    def _resolve_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        self.device = self._resolve_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs = {}
        if self.device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16
            model_kwargs["device_map"] = "auto"

        base_model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        if self.device in {"cpu", "mps"}:
            dtype = torch.float16 if self.device == "mps" else torch.float32
            base_model = base_model.to(dtype=dtype)
            base_model = base_model.to(self.device)

        self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
        self.model.eval()
