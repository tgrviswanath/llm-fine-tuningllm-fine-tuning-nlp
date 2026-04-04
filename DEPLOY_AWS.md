# AWS Deployment Guide — Project 19 LLM Fine-Tuning

---

## AWS Services for LLM Fine-Tuning

### 1. Ready-to-Use AI (No Training Needed)

| Service                    | What it does                                                                 | When to use                                        |
|----------------------------|------------------------------------------------------------------------------|----------------------------------------------------|
| **Amazon Bedrock**         | Claude/Titan/Llama models — no fine-tuning required                         | When base model quality is sufficient              |
| **Amazon Bedrock Custom**  | Fine-tune Titan/Llama on your Alpaca-style instruction dataset               | Replace your QLoRA + TinyLlama pipeline            |
| **AWS SageMaker JumpStart**| One-click fine-tuning of Llama 2/3, Mistral, Falcon on your dataset         | When you need managed fine-tuning with GPU         |

> **Amazon Bedrock Custom Model** or **SageMaker JumpStart** replace your QLoRA + PEFT + TRL pipeline. SageMaker handles GPU provisioning, distributed training, and model registry automatically.

### 2. Host Your Own Training (Keep Current Stack)

| Service                    | What it does                                                        | When to use                                           |
|----------------------------|---------------------------------------------------------------------|-------------------------------------------------------|
| **AWS SageMaker Training** | Run your QLoRA fine-tuning job on GPU instances (ml.g5.2xlarge)     | When you need full control over training             |
| **Amazon ECS Fargate**     | Run training service + backend containers                           | Best match for your current microservice architecture |
| **Amazon ECR**             | Store your Docker images                                            | Used with SageMaker, ECS, or App Runner               |

### 3. Supporting Services

| Service                  | Purpose                                                                   |
|--------------------------|---------------------------------------------------------------------------|
| **Amazon S3**            | Store training datasets, LoRA adapters, and model checkpoints             |
| **AWS SageMaker Experiments** | Track training runs, loss curves, hyperparameters (replaces manual tracking) |
| **AWS Secrets Manager**  | Store API keys and connection strings instead of .env files               |
| **Amazon CloudWatch**    | Track training job status, GPU utilization, loss metrics                  |

---

## Recommended Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  S3 + CloudFront — React Training Dashboard Frontend        │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTPS
┌──────────────────────▼──────────────────────────────────────┐
│  AWS App Runner — Backend (FastAPI :8000)                   │
└──────────────────────┬──────────────────────────────────────┘
                       │ Internal
        ┌──────────────┴──────────────┐
        │ Option A                    │ Option B
        ▼                             ▼
┌───────────────────┐    ┌────────────────────────────────────┐
│ ECS Fargate       │    │ SageMaker Training Job             │
│ Training :8001    │    │ (ml.g5.2xlarge GPU)                │
│ QLoRA+PEFT+TRL    │    │ + SageMaker Endpoint (inference)   │
│ TinyLlama         │    │ + Bedrock (base model fallback)    │
└───────────────────┘    └────────────────────────────────────┘
```

---

## Prerequisites

```bash
aws configure
AWS_REGION=eu-west-2
AWS_ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
```

---

## Step 1 — Create ECR and Push Images

```bash
aws ecr create-repository --repository-name llmfinetune/training --region $AWS_REGION
aws ecr create-repository --repository-name llmfinetune/backend --region $AWS_REGION
ECR=$AWS_ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $ECR
docker build -f docker/Dockerfile.training -t $ECR/llmfinetune/training:latest ./training
docker push $ECR/llmfinetune/training:latest
docker build -f docker/Dockerfile.backend -t $ECR/llmfinetune/backend:latest ./backend
docker push $ECR/llmfinetune/backend:latest
```

---

## Step 2 — Create S3 Bucket for Training Data and Adapters

```bash
aws s3 mb s3://llm-finetune-$AWS_ACCOUNT --region $AWS_REGION
aws s3 mb s3://llm-adapters-$AWS_ACCOUNT --region $AWS_REGION
```

---

## Step 3 — Deploy with App Runner

```bash
aws apprunner create-service \
  --service-name llmfinetune-backend \
  --source-configuration '{
    "ImageRepository": {
      "ImageIdentifier": "'$ECR'/llmfinetune/backend:latest",
      "ImageRepositoryType": "ECR",
      "ImageConfiguration": {
        "Port": "8000",
        "RuntimeEnvironmentVariables": {
          "TRAINING_SERVICE_URL": "http://training:8001"
        }
      }
    }
  }' \
  --instance-configuration '{"Cpu": "1 vCPU", "Memory": "2 GB"}' \
  --region $AWS_REGION
```

---

## Option B — Use SageMaker for Fine-Tuning

```python
import boto3
import sagemaker
from sagemaker.huggingface import HuggingFace

def start_fine_tuning(s3_data_uri: str) -> str:
    huggingface_estimator = HuggingFace(
        entry_point="train.py",
        source_dir="./training",
        instance_type="ml.g5.2xlarge",
        instance_count=1,
        role=sagemaker.get_execution_role(),
        transformers_version="4.36",
        pytorch_version="2.1",
        py_version="py310",
        hyperparameters={
            "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "epochs": 1,
            "per_device_train_batch_size": 4,
            "learning_rate": 2e-4,
            "lora_r": 8,
            "lora_alpha": 16
        }
    )
    huggingface_estimator.fit({"training": s3_data_uri})
    return huggingface_estimator.latest_training_job.name
```

---

## Estimated Monthly Cost

| Service                    | Tier              | Est. Cost          |
|----------------------------|-------------------|--------------------|
| App Runner (backend)       | 1 vCPU / 2 GB     | ~$20–25/month      |
| ECS Fargate (training)     | 2 vCPU / 8 GB     | ~$40–60/month      |
| ECR + S3                   | Standard          | ~$3–7/month        |
| SageMaker (ml.g5.2xlarge)  | Per training hour | ~$1.52/hour        |
| **Total (Option A)**       |                   | **~$63–92/month**  |
| **Total (Option B)**       |                   | **~$23–32/month + training cost** |

For exact estimates → https://calculator.aws

---

## Teardown

```bash
aws ecr delete-repository --repository-name llmfinetune/backend --force
aws ecr delete-repository --repository-name llmfinetune/training --force
aws s3 rm s3://llm-finetune-$AWS_ACCOUNT --recursive
aws s3 rb s3://llm-finetune-$AWS_ACCOUNT
aws s3 rm s3://llm-adapters-$AWS_ACCOUNT --recursive
aws s3 rb s3://llm-adapters-$AWS_ACCOUNT
```
