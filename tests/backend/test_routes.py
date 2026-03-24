import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

MOCK_STATUS = {
    "status": "completed", "progress": 100, "current_epoch": 1,
    "total_epochs": 1, "loss_history": [{"step": 10, "loss": 1.23}],
    "metrics": {"final_loss": 1.23, "total_steps": 125},
    "error": "", "model_path": "./outputs",
}

MOCK_INFER = {
    "answer": "Machine learning is a subset of AI.",
    "source": "ollama-base",
    "prompt": "### Instruction:\nExplain ML\n\n### Response:\n",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200


@patch("app.core.service.start_training", new_callable=AsyncMock,
       return_value={"message": "Training started", "status": "running"})
def test_start_training(mock_start):
    r = client.post("/api/v1/training/start")
    assert r.status_code == 200
    assert r.json()["status"] == "running"


@patch("app.core.service.get_status", new_callable=AsyncMock, return_value=MOCK_STATUS)
def test_get_status(mock_status):
    r = client.get("/api/v1/training/status")
    assert r.status_code == 200
    assert r.json()["status"] == "completed"
    assert r.json()["progress"] == 100


@patch("app.core.service.infer", new_callable=AsyncMock, return_value=MOCK_INFER)
def test_infer(mock_infer):
    r = client.post("/api/v1/infer", json={
        "instruction": "Explain ML", "input_text": "", "use_finetuned": False
    })
    assert r.status_code == 200
    assert "answer" in r.json()
    assert r.json()["source"] == "ollama-base"


def test_infer_empty_instruction():
    r = client.post("/api/v1/infer", json={
        "instruction": "  ", "input_text": "", "use_finetuned": False
    })
    assert r.status_code in (400, 422, 503)
