# Project 19 - LLM Fine-Tuning

Microservice system for QLoRA fine-tuning of TinyLlama-1.1B on the Alpaca instruction dataset, with a live training dashboard and inference UI.

## Architecture

```
Frontend :3000  →  Backend :8000  →  Training Service :8001
  React/MUI        FastAPI/httpx      PEFT + TRL + Ollama
```

> Note: This project uses `training/` instead of `nlp-service/` — the service manages model training, not just inference.

## What's Different from Previous Projects

| Project | Task | Key Tools |
|---------|------|-----------|
| 1-4 | Classification | scikit-learn |
| 6 | BERT fine-tuning | HuggingFace Trainer |
| 15-18 | Inference only | Whisper, Ollama, FAISS |
| **19** | **LLM fine-tuning** | **QLoRA, PEFT, TRL SFTTrainer** |

## Training Service — 4 modules

| File | Role |
|------|------|
| `dataset.py` | Downloads Alpaca, formats as `### Instruction / ### Response` |
| `trainer.py` | QLoRA fine-tuning in background thread, streams loss to job state |
| `inference.py` | Loads fine-tuned LoRA adapter or falls back to Ollama |
| `routes.py` | `/start`, `/status`, `/infer` endpoints |

## Fine-Tuning Details

| Setting | Value |
|---------|-------|
| Base model | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |
| Method | QLoRA (4-bit quantization on GPU, CPU fallback) |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Target modules | q_proj, v_proj |
| Dataset | Alpaca (500 samples) |
| Epochs | 1 |
| Batch size | 4 |
| Learning rate | 2e-4 |

## Local Run

```bash
# Prerequisites - Ollama for base model inference (optional)
ollama pull llama3.2

# Terminal 1 - Training Service
cd training && python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8001

# Terminal 2 - Backend
cd backend && python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Terminal 3 - Frontend
cd frontend && npm install && npm start
```

- Training Service: http://localhost:8001/docs
- Backend API: http://localhost:8000/docs
- Frontend UI: http://localhost:3000

## UI Features

### Training Dashboard tab
- Config summary (model, method, dataset, hyperparams)
- Start fine-tuning button
- Live progress bar + epoch counter (polls every 3s)
- Real-time loss curve chart (Recharts LineChart)
- Model metrics table (trainable params, final loss, device)

### Test Model tab
- 4 quick example prompts
- Instruction + optional input fields
- Toggle: Ollama base model ↔ fine-tuned model
- Response with source badge (fine-tuned / ollama-base)

## Notes

- Training runs in a background thread — UI stays responsive
- Fine-tuned adapter saved to `training/outputs/`
- GPU (CUDA) uses 4-bit quantization; CPU fallback works but is slow
- bitsandbytes 4-bit only works on Linux/GPU — on Windows CPU, quantization is skipped automatically
