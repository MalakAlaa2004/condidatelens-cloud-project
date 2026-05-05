"""Model loading utilities for base Phi model and LoRA adapter.

Includes GPU-safety features for low-VRAM laptops (e.g. 4 GB RTX 3050):
  - 4-bit quantization via BitsAndBytes to keep the model under ~2.5 GB VRAM
  - CUDA memory fraction capped at 85 % so the OS / display driver keeps headroom
  - Automatic fallback to CPU if GPU loading fails
"""
from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from resume_parser.config import ADAPTER_PATH, MODEL_NAME

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# GPU safety constants – tuned for a 4 GB laptop GPU
# ---------------------------------------------------------------------------
_CUDA_MEMORY_FRACTION = 0.85        # leave 15 % VRAM for OS / display
_USE_4BIT_QUANTIZATION = True       # keeps Phi-3.5-mini under ~2.5 GB


def flush_gpu_memory() -> None:
    """Explicitly free cached CUDA memory and run garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@dataclass
class ResumeModel:
    """Container for tokenizer + model with lazy loading."""

    model_name: str = MODEL_NAME
    adapter_path: str = ADAPTER_PATH
    skip_adapter: bool = False

    def __post_init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.device = None

    def _resolve_adapter_path(self) -> Path:
        configured = Path(self.adapter_path)
        if configured.exists():
            return configured.resolve()

        project_root = Path(__file__).resolve().parent.parent
        fallback = (project_root / self.adapter_path).resolve()
        if fallback.exists():
            return fallback

        raise FileNotFoundError(
            f"LoRA adapter not found. Checked: '{configured}' and '{fallback}'."
        )

    def _resolve_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # ------------------------------------------------------------------
    # Safe GPU loading with 4-bit quantization + automatic CPU fallback
    # ------------------------------------------------------------------
    def _load_on_gpu(self, adapter_path: Path) -> None:
        """Attempt to load the model on the GPU with 4-bit quantization."""
        # Cap VRAM so we never starve the OS / driver
        torch.cuda.set_per_process_memory_fraction(_CUDA_MEMORY_FRACTION)
        flush_gpu_memory()

        model_kwargs: dict = {
            "device_map": "auto",
        }

        if _USE_4BIT_QUANTIZATION:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16

        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name, **model_kwargs
        )
        if self.skip_adapter:
            self.model = base_model
            logger.info("Skipping LoRA adapter (zero-shot mode)")
        else:
            self.model = PeftModel.from_pretrained(base_model, str(adapter_path))
        self.model.eval()
        self.device = "cuda"
        vram_used = torch.cuda.memory_allocated() / 1024 ** 3
        logger.info("Model loaded on GPU – %.2f GB VRAM used", vram_used)

    def _load_on_cpu(self, adapter_path: Path) -> None:
        """Fallback: load the model on the CPU in float32 to avoid dtype crashes on Fargate."""
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32,
        )
        base_model = base_model.to("cpu")
        if self.skip_adapter:
            self.model = base_model
            logger.info("Skipping LoRA adapter (zero-shot mode)")
        else:
            self.model = PeftModel.from_pretrained(base_model, str(adapter_path))
        self.model.eval()
        self.device = "cpu"
        logger.info("Model loaded on CPU (float32)")

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        adapter_path = self._resolve_adapter_path()

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        preferred = self._resolve_device()

        if preferred == "cuda":
            try:
                self._load_on_gpu(adapter_path)
                return
            except Exception as exc:
                logger.warning(
                    "GPU load failed (%s). Falling back to CPU.", exc
                )
                flush_gpu_memory()

        if preferred == "mps":
            try:
                base_model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                ).to("mps")
                self.model = PeftModel.from_pretrained(
                    base_model, str(adapter_path)
                )
                self.model.eval()
                self.device = "mps"
                return
            except Exception as exc:
                logger.warning(
                    "MPS load failed (%s). Falling back to CPU.", exc
                )

        self._load_on_cpu(adapter_path)
