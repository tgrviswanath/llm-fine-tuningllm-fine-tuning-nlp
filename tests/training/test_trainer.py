import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_status_idle():
    r = client.get("/api/v1/training/status")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert data["status"] in ("idle", "running", "completed", "failed")


def test_infer_empty_instruction():
    r = client.post("/api/v1/training/infer", json={
        "instruction": "  ", "input_text": "", "use_finetuned": False
    })
    assert r.status_code == 400


@patch("app.core.inference.infer_ollama", return_value="Machine learning is a subset of AI.")
def test_infer_ollama_fallback(mock_ollama):
    r = client.post("/api/v1/training/infer", json={
        "instruction": "Explain machine learning", "input_text": "", "use_finetuned": False
    })
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert data["source"] == "ollama-base"


def test_dataset_format():
    from app.core.dataset import format_sample
    sample = {
        "instruction": "Explain AI",
        "input": "in simple terms",
        "output": "AI is the simulation of human intelligence.",
    }
    result = format_sample(sample)
    assert "### Instruction:" in result["text"]
    assert "### Response:" in result["text"]
    assert "Explain AI" in result["text"]


def test_start_training_conflict():
    """Starting training twice should return 409."""
    from app.core import trainer
    original = trainer._job["status"]
    trainer._job["status"] = "running"
    r = client.post("/api/v1/training/start")
    assert r.status_code == 409
    trainer._job["status"] = original
