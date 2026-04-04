# GCP Deployment Guide — Project 19 LLM Fine-Tuning

---

## GCP Services for LLM Fine-Tuning

### 1. Ready-to-Use AI (No Training Needed)

| Service                              | What it does                                                                 | When to use                                        |
|--------------------------------------|------------------------------------------------------------------------------|----------------------------------------------------|
| **Vertex AI Gemini**                 | Gemini Pro — no fine-tuning required                                         | When base model quality is sufficient              |
| **Vertex AI Supervised Tuning**      | Fine-tune Gemini on your Alpaca-style instruction dataset                    | Replace your QLoRA + TinyLlama pipeline            |
| **Vertex AI Model Garden**           | Fine-tune Llama 2/3, Mistral on managed GPU infrastructure                  | When you need full control over training           |

> **Vertex AI Supervised Tuning** or **Model Garden** replace your QLoRA + PEFT + TRL pipeline. Vertex AI handles GPU provisioning, experiment tracking, and model registry automatically.

### 2. Host Your Own Training (Keep Current Stack)

| Service                    | What it does                                                        | When to use                                           |
|----------------------------|---------------------------------------------------------------------|-------------------------------------------------------|
| **Cloud Run**              | Run backend container — serverless, scales to zero                  | Best match for your current microservice architecture |
| **Vertex AI Training**     | Run QLoRA fine-tuning job on GPU instances (A100/T4)                | When you need GPU for training                        |
| **Artifact Registry**      | Store your Docker images                                            | Used with Cloud Run or Vertex AI Training             |

### 3. Supporting Services

| Service                        | Purpose                                                                   |
|--------------------------------|---------------------------------------------------------------------------|
| **Cloud Storage**              | Store training datasets, LoRA adapters, and model checkpoints             |
| **Vertex AI Experiments**      | Track training runs, loss curves, hyperparameters                         |
| **Secret Manager**             | Store API keys and connection strings instead of .env files               |
| **Cloud Monitoring + Logging** | Track training job status, GPU utilization, loss metrics                  |

---

## Recommended Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Firebase Hosting — React Training Dashboard                │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTPS
┌──────────────────────▼──────────────────────────────────────┐
│  Cloud Run — Backend (FastAPI :8000)                        │
└──────────────────────┬──────────────────────────────────────┘
                       │ Internal HTTPS
        ┌──────────────┴──────────────┐
        │ Option A                    │ Option B
        ▼                             ▼
┌───────────────────┐    ┌────────────────────────────────────┐
│ Cloud Run         │    │ Vertex AI Training Job             │
│ Training :8001    │    │ (NVIDIA A100 GPU)                  │
│ QLoRA+PEFT+TRL    │    │ + Vertex AI Endpoint (inference)   │
│ TinyLlama         │    │ + Vertex AI Gemini (base fallback) │
└───────────────────┘    └────────────────────────────────────┘
```

---

## Prerequisites

```bash
gcloud auth login
gcloud projects create llmfinetune-project --name="LLM Fine-Tuning"
gcloud config set project llmfinetune-project
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com aiplatform.googleapis.com \
  storage.googleapis.com cloudbuild.googleapis.com
```

---

## Step 1 — Create Artifact Registry and Push Images

```bash
GCP_REGION=europe-west2
gcloud artifacts repositories create llmfinetune-repo \
  --repository-format=docker --location=$GCP_REGION
gcloud auth configure-docker $GCP_REGION-docker.pkg.dev
AR=$GCP_REGION-docker.pkg.dev/llmfinetune-project/llmfinetune-repo
docker build -f docker/Dockerfile.training -t $AR/training:latest ./training
docker push $AR/training:latest
docker build -f docker/Dockerfile.backend -t $AR/backend:latest ./backend
docker push $AR/backend:latest
```

---

## Step 2 — Create Cloud Storage for Training Data

```bash
gsutil mb -l $GCP_REGION gs://llm-finetune-llmfinetune-project
gsutil mb -l $GCP_REGION gs://llm-adapters-llmfinetune-project
```

---

## Step 3 — Deploy to Cloud Run

```bash
gcloud run deploy backend \
  --image $AR/backend:latest --region $GCP_REGION \
  --port 8000 --allow-unauthenticated \
  --min-instances 1 --max-instances 5 --memory 1Gi --cpu 1 \
  --set-env-vars TRAINING_SERVICE_URL=http://training:8001
```

---

## Option B — Use Vertex AI Supervised Tuning

```python
import vertexai
from vertexai.preview.tuning import sft

vertexai.init(project="llmfinetune-project", location="europe-west2")

def start_fine_tuning(training_data_uri: str) -> str:
    tuning_job = sft.train(
        source_model="gemini-1.0-pro-002",
        train_dataset=training_data_uri,
        tuned_model_display_name="alpaca-fine-tuned",
        epochs=1,
        learning_rate_multiplier=1.0
    )
    return tuning_job.resource_name

def infer(tuned_model_name: str, prompt: str) -> str:
    from vertexai.generative_models import GenerativeModel
    model = GenerativeModel(tuned_model_name)
    return model.generate_content(prompt).text
```

Add to requirements.txt: `google-cloud-aiplatform>=1.50.0`

---

## Estimated Monthly Cost

| Service                    | Tier                  | Est. Cost          |
|----------------------------|-----------------------|--------------------|
| Cloud Run (backend)        | 1 vCPU / 1 GB         | ~$10–15/month      |
| Cloud Run (training)       | 2 vCPU / 8 GB         | ~$25–40/month      |
| Artifact Registry          | Storage               | ~$1–2/month        |
| Firebase Hosting           | Free tier             | $0                 |
| Cloud Storage              | Standard              | ~$2–5/month        |
| Vertex AI Training (A100)  | Per GPU hour          | ~$3.67/hour        |
| **Total (Option A)**       |                       | **~$38–62/month**  |
| **Total (Option B)**       |                       | **~$13–22/month + training cost** |

For exact estimates → https://cloud.google.com/products/calculator

---

## Teardown

```bash
gcloud run services delete backend --region $GCP_REGION --quiet
gcloud artifacts repositories delete llmfinetune-repo --location=$GCP_REGION --quiet
gsutil rm -r gs://llm-finetune-llmfinetune-project
gsutil rm -r gs://llm-adapters-llmfinetune-project
gcloud projects delete llmfinetune-project
```
