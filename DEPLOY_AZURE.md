# Azure Deployment Guide — Project 19 LLM Fine-Tuning

---

## Azure Services for LLM Fine-Tuning

### 1. Ready-to-Use AI (No Training Needed)

| Service                              | What it does                                                                 | When to use                                        |
|--------------------------------------|------------------------------------------------------------------------------|----------------------------------------------------|
| **Azure OpenAI Service**             | GPT-4/GPT-3.5 — no fine-tuning required                                     | When base model quality is sufficient              |
| **Azure OpenAI Fine-Tuning**         | Fine-tune GPT-3.5-turbo on your Alpaca-style instruction dataset             | Replace your QLoRA + TinyLlama pipeline            |
| **Azure Machine Learning**           | Managed fine-tuning of Llama 2/3, Mistral on GPU compute clusters           | When you need full control over training           |

> **Azure OpenAI Fine-Tuning** or **Azure Machine Learning** replace your QLoRA + PEFT + TRL pipeline. Azure ML handles GPU provisioning, experiment tracking, and model registry automatically.

### 2. Host Your Own Training (Keep Current Stack)

| Service                        | What it does                                                        | When to use                                           |
|--------------------------------|---------------------------------------------------------------------|-------------------------------------------------------|
| **Azure Container Apps**       | Run training service + backend containers                           | Best match for your current microservice architecture |
| **Azure Container Registry**   | Store your Docker images                                            | Used with Container Apps or AKS                       |
| **Azure Machine Learning Compute** | GPU compute clusters for QLoRA fine-tuning (NC-series VMs)     | When you need GPU for training                        |

### 3. Supporting Services

| Service                       | Purpose                                                                  |
|-------------------------------|--------------------------------------------------------------------------|
| **Azure Blob Storage**        | Store training datasets, LoRA adapters, and model checkpoints            |
| **Azure Machine Learning**    | Track training runs, loss curves, hyperparameters                        |
| **Azure Key Vault**           | Store API keys and connection strings instead of .env files              |
| **Azure Monitor + App Insights** | Track training job status, GPU utilization, loss metrics             |

---

## Recommended Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Azure Static Web Apps — React Training Dashboard           │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTPS
┌──────────────────────▼──────────────────────────────────────┐
│  Azure Container Apps — Backend (FastAPI :8000)             │
└──────────────────────┬──────────────────────────────────────┘
                       │ Internal
        ┌──────────────┴──────────────┐
        │ Option A                    │ Option B
        ▼                             ▼
┌───────────────────┐    ┌────────────────────────────────────┐
│ Container Apps    │    │ Azure ML Training Job              │
│ Training :8001    │    │ (Standard_NC6s_v3 GPU)             │
│ QLoRA+PEFT+TRL    │    │ + Azure ML Endpoint (inference)    │
│ TinyLlama         │    │ + Azure OpenAI (base fallback)     │
└───────────────────┘    └────────────────────────────────────┘
```

---

## Prerequisites

```bash
az login
az group create --name rg-llm-finetune --location uksouth
az extension add --name containerapp --upgrade
az extension add --name ml --upgrade
```

---

## Step 1 — Create Container Registry and Push Images

```bash
az acr create --resource-group rg-llm-finetune --name llmfinetuneacr --sku Basic --admin-enabled true
az acr login --name llmfinetuneacr
ACR=llmfinetuneacr.azurecr.io
docker build -f docker/Dockerfile.training -t $ACR/training:latest ./training
docker push $ACR/training:latest
docker build -f docker/Dockerfile.backend -t $ACR/backend:latest ./backend
docker push $ACR/backend:latest
```

---

## Step 2 — Create Blob Storage for Training Data

```bash
az storage account create --name llmfinetunedata --resource-group rg-llm-finetune --sku Standard_LRS
az storage container create --name datasets --account-name llmfinetunedata
az storage container create --name adapters --account-name llmfinetunedata
```

---

## Step 3 — Deploy Container Apps

```bash
az containerapp env create --name llmfinetune-env --resource-group rg-llm-finetune --location uksouth

az containerapp create \
  --name training --resource-group rg-llm-finetune \
  --environment llmfinetune-env --image $ACR/training:latest \
  --registry-server $ACR --target-port 8001 --ingress internal \
  --min-replicas 1 --max-replicas 1 --cpu 2 --memory 8.0Gi

az containerapp create \
  --name backend --resource-group rg-llm-finetune \
  --environment llmfinetune-env --image $ACR/backend:latest \
  --registry-server $ACR --target-port 8000 --ingress external \
  --min-replicas 1 --max-replicas 5 --cpu 0.5 --memory 1.0Gi \
  --env-vars TRAINING_SERVICE_URL=http://training:8001
```

---

## Option B — Use Azure Machine Learning for Fine-Tuning

```python
from azure.ai.ml import MLClient, command
from azure.ai.ml.entities import Environment, AmlCompute
from azure.identity import DefaultAzureCredential

ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
    resource_group_name="rg-llm-finetune",
    workspace_name="llm-finetune-ws"
)

def start_fine_tuning(data_asset_name: str) -> str:
    job = command(
        code="./training",
        command="python train.py --model_id TinyLlama/TinyLlama-1.1B-Chat-v1.0 --epochs 1 --lora_r 8",
        environment="azureml:AzureML-pytorch-2.1-ubuntu20.04-py38-cuda11.8-gpu:1",
        compute="gpu-cluster",
        inputs={"training_data": ml_client.data.get(data_asset_name, label="latest")}
    )
    returned_job = ml_client.jobs.create_or_update(job)
    return returned_job.name
```

---

## Estimated Monthly Cost

| Service                  | Tier      | Est. Cost          |
|--------------------------|-----------|--------------------|
| Container Apps (backend) | 0.5 vCPU  | ~$10–15/month      |
| Container Apps (training)| 2 vCPU    | ~$25–35/month      |
| Container Registry       | Basic     | ~$5/month          |
| Static Web Apps          | Free      | $0                 |
| Blob Storage             | LRS       | ~$2–5/month        |
| Azure ML GPU (NC6s_v3)   | Per hour  | ~$3.06/hour        |
| **Total (Option A)**     |           | **~$42–60/month**  |
| **Total (Option B)**     |           | **~$17–25/month + training cost** |

For exact estimates → https://calculator.azure.com

---

## Teardown

```bash
az group delete --name rg-llm-finetune --yes --no-wait
```
