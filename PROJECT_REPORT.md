# CandidateLens Project Report

## 1. Problem statement and target users

- Problem: Recruiters manually scan unstructured resumes to find skills, roles, and experience, which is slow and inconsistent.
- Solution objective: Convert resume text into structured JSON with a fixed schema for indexing and search.
- Target users: HR teams and technical recruiters.
- Why this semester: The task is objective, benchmarkable, and directly maps to NLU evaluation.

## 2. Project summary in plain language

CandidateLens reads resume text and returns a consistent JSON profile. The system extracts 10 predefined entities such as Name, Skills, Degree, and Companies worked at. It uses Phi-3.5-mini-instruct with a LoRA adapter trained for this extraction task. Users paste text or upload a text file in Streamlit and receive schema-validated JSON output. The output can be downloaded and used directly for database ingestion.

## 3. Core modules

Essential modules:

1. Entity Extraction Engine: base model + LoRA adapter inference.
2. Schema Validation Layer: normalizes and validates output against canonical schema.
3. Streamlit Inference UI: single-page app for input, extraction, and export.
4. Evaluation and Metrics Export: benchmark script with per-entity metrics and macro F1 export.

## 4. Course mapping and academic contribution

- Natural Language Understanding:
  - LoRA fine-tuning for structured extraction
  - baseline vs fine-tuned comparison using macro F1 and per-entity metrics
- Cloud Computing:
  - hosted inference through Streamlit Cloud (service deployment model)
  - reproducible deployment packaging and artifact-based serving

## 5. Technical approach and stack

- Base model: microsoft/Phi-3.5-mini-instruct
- Adaptation: LoRA (rank 16, alpha 32)
- Runtime: Python, PyTorch, Transformers, PEFT
- Interface: Streamlit
- Validation: JSON Schema via jsonschema
- Architecture style: modular monolith (UI + inference in one deployable app)

## 6. Data, inputs, and constraints

- Dataset: Entity Recognition in Resumes (Kaggle format JSONL)
- Observed split (notebook): train 170, validation 25, test 25
- Input format: raw resume text
- Limitations:
  - class imbalance across entity types
  - noisy spans and offset mismatches in source labels
- Privacy note: resumes contain personal data; use only for academic benchmarking.

## 7. AI/model plan

- Baseline: zero-shot Phi-3.5-mini-instruct
- Improvement: LoRA fine-tuning for resume entity extraction
- Output format: strict JSON schema with 10 keys
- Current recommendation: deploy existing trained adapter; retrain only if schema/targets change.

## 8. Deployment plan

Final deployed version:

1. Streamlit app deployment for free hosting
2. Single service combines input UI and inference
3. Schema validation and output export included in app

Why meaningful:

- It demonstrates practical service deployment with reproducible packaging and no manual local-only setup.

## 9. Evaluation plan

- Primary metric: macro-average F1 across 10 entities
- Secondary metric: JSON validity rate
- Comparison: base model vs LoRA adapter
- Export artifacts:
  - metrics_summary.json
  - metrics_per_entity.json
  - metrics_per_entity.csv

## 10. Scope control and MVV

- MVV:
  - Streamlit app
  - valid structured JSON output
  - extraction for Name, Email Address, Skills at minimum
- Stretch:
  - constrained decoding for higher validity
  - data augmentation for weak classes
- First cut if schedule tight:
  - augmentation experiments and advanced visual analytics

## 11. Team role split

1. AI Lead: model selection, LoRA configuration, training/evaluation strategy
2. Data Specialist: dataset cleaning, label alignment, split management
3. NLU Specialist: prompt/instruction formatting and schema alignment
4. Software Lead: Streamlit app and parser modules
5. Ops Lead: deployment packaging and reproducibility
6. Monitoring Lead: evaluation exports and run tracking

## 12. Demo scenario

1. Open Streamlit app.
2. Paste resume text or upload txt.
3. Click Extract Structured JSON.
4. View normalized JSON output.
5. Verify schema validation status.
6. Download JSON artifact.
7. (Optional) run metrics export script for benchmark evidence.

## 13. Risks, ethics, and constraints

- Risk: class imbalance may reduce F1 on low-frequency entities.
  - Mitigation: report macro F1 and per-entity performance.
- Risk: malformed generations.
  - Mitigation: schema normalization + validation + error reporting.
- Ethics: extraction only, no ranking or recommendation decisions.
- Compute constraint: training is expensive; deployment uses existing adapter to avoid retraining cost.
