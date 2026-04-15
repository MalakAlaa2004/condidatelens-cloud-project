---
base_model: microsoft/Phi-3.5-mini-instruct
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- structured-output
- resume-parsing
- nlu-project
---

# CandidateLens LoRA Adapter Model Card

## Model Details

- Base model: microsoft/Phi-3.5-mini-instruct
- Adaptation method: LoRA (PEFT)
- Task: structured entity extraction from resume text
- Output contract: fixed 10-field JSON schema

## Target Entities

1. Name
2. Email Address
3. Location
4. Companies worked at
5. Designation
6. Degree
7. College Name
8. Graduation Year
9. Skills
10. Years of Experience

## Training Setup (from notebook run)

- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Reported trainable params: 8.9M (~0.23%)
- Epochs: 5
- Optimizer: paged_adamw_8bit
- Quantization during run: 4-bit NF4

## Dataset

- Source: Entity Recognition in Resumes (JSONL)
- Reported volume: 220 resumes
- Reported split: train 170, val 25, test 25

## Evaluation Snapshot

Notebook summary values:

- Baseline macro F1: 0.4636
- Fine-tuned macro F1: 0.6064
- Baseline JSON validity: 68.0%
- Fine-tuned JSON validity: 72.0%

## Intended Use

- Resume parsing into structured fields for search and analytics workflows.

## Out-of-Scope Use

- Candidate ranking, automated hiring decisions, or fairness-critical decisions.

## Risks and Limitations

- Output quality varies by resume format and label imbalance.
- Model may still produce invalid JSON without post-processing.
- Personal data handling must comply with policy and regulation.

## Inference Usage

Use this adapter with the base model through:

- streamlit_app.py for interactive use
- demo.py for CLI use

Both paths apply schema normalization and validation.
