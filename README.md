# CandidateLens: Structured Resume Extraction with LoRA

CandidateLens converts unstructured resume text into a consistent JSON profile with 10 target entities.

This repository now supports a split architecture:

1. Streamlit frontend for UI and visualization
2. FastAPI inference backend for model serving (for AWS deployment)

For free-tier-friendly operation, the frontend can run with:

1. remote backend when available (recommended for demos)
2. local fallback when backend is off

## Target Output Schema

Canonical schema is defined in:

- schemas/resume_schema.json

Entity keys:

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

## Project Structure

- streamlit_app.py: Streamlit frontend (remote API + local fallback)
- backend_inference_api.py: FastAPI inference service
- run_backend_api.py: local entrypoint for backend service
- demo.py: command-line demo
- resume_parser/: reusable model, parser, schema, and metrics modules
- evaluate_and_export.py: run benchmark and export metrics artifacts
- schemas/resume_schema.json: strict schema contract
- resume_parser_lora_adapter/: LoRA adapter weights
- resume_parser_lora.ipynb: original training and evaluation notebook
- PROJECT_REPORT.md: submission-ready report mapped to approval template

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Streamlit App (Recommended)

```bash
.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py
```

If you are on Windows PowerShell with strict execution policy, do not rely on `Activate.ps1`.
Use the venv Python path directly as shown above.

What you get:

1. Resume text input or txt upload
2. Color-coded entity highlighting
3. Structured JSON extraction
4. Schema validation status
5. JSON download button

## Run Backend API (for AWS-style architecture)

```bash
.venv\\Scripts\\python.exe run_backend_api.py
```

Default backend endpoint:

- <http://localhost:8000/extract>

Then in Streamlit sidebar, set Backend API URL to:

- <http://localhost:8000>

Backend runtime behavior:

1. Uses FastAPI when compatible with local Python runtime
2. Falls back to Flask automatically on runtimes where FastAPI/Pydantic has compatibility issues

## CloudWatch Metrics Hooks

The backend can push lightweight inference metrics:

1. RequestsCount
2. JSONValidityRate
3. LatencyMs

Enable with environment variables:

```bash
set ENABLE_CLOUDWATCH_METRICS=true
set AWS_REGION=us-east-1
set CLOUDWATCH_NAMESPACE=CandidateLens/Inference
```

If metrics push fails, inference continues (telemetry is non-blocking).

## Run CLI Demo

```bash
python demo.py
```

## Evaluate and Export Metrics

```bash
python evaluate_and_export.py --dataset "Entity Recognition in Resumes.json" --max-samples 25 --output-dir outputs/eval_run
```

Generated files:

1. outputs/eval_run/metrics_summary.json
2. outputs/eval_run/metrics_per_entity.json
3. outputs/eval_run/metrics_per_entity.csv

Training visualizations from notebook runs are stored in:

1. plots/train_vs_val.png
2. plots/F1_Score.png
3. plots/Per_Entry_metrics.png
4. plots/Validy_Rate.png

In the Streamlit app, open the "Training Evidence" tab to view all plot images and any exported JSON/CSV evaluation artifacts under outputs/.

## Deployment on Streamlit Cloud (Free)

1. Push this repository to GitHub.
2. In Streamlit Cloud, create a new app from repo.
3. Set main file as streamlit_app.py.
4. Deploy.

## One-File AWS Provisioning (CloudFormation)

If you want near one-click AWS setup, use:

- aws/candidatelens-all-in-one-stack.json
- aws/candidatelens-parameters.example.json

Deploy command:

```bash
aws cloudformation deploy \
  --stack-name candidatelens-stack \
  --template-file aws/candidatelens-all-in-one-stack.json \
  --parameter-overrides file://aws/candidatelens-parameters.example.json \
  --capabilities CAPABILITY_NAMED_IAM
```

If you already created your bucket and the 3 folders, set `ExistingArtifactsBucketName` in `aws/candidatelens-parameters.example.json`.
The stack will reuse that bucket and skip creating a new one.

This stack creates:

1. EC2 backend host
2. IAM role/profile with S3 + CloudWatch metric permissions
3. S3 artifacts bucket
4. CloudWatch dashboard (RequestsCount, JSONValidityRate, LatencyMs)

No separate frontend/backend split is required for this project version.

If using AWS backend, set Streamlit secret or environment variable:

- `BACKEND_API_URL=https://your-api-domain`

## Free-Tier Runtime Strategy

1. Keep Streamlit frontend always available.
2. Keep GPU backend off by default to avoid cost.
3. Start backend only during demos/tests.
4. Use Streamlit Auto mode to fall back to local when backend is unavailable.

## Retraining: Required or Not?

Retraining is not required for deployment if:

1. You keep the same base model (Phi-3.5-mini-instruct)
2. You keep the same LoRA adapter
3. You keep the same target schema

Retrain only if schema or performance targets change.

## Cloud Note for Course Mapping

For this final version, deployment is Streamlit-hosted.

Cloud contribution in report remains valid through:

1. Reproducible hosted inference service
2. Adapter/model artifact management
3. Optional extension path to AWS logging/storage if required by examiner
