from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.core.trainer import start_training, get_job_status
from app.core.inference import infer

router = APIRouter(prefix="/api/v1/training", tags=["llm-fine-tuning"])


class InferInput(BaseModel):
    instruction: str
    input_text: str = ""
    use_finetuned: bool = False


@router.post("/start")
def start():
    result = start_training()
    if not result["started"]:
        raise HTTPException(status_code=409, detail=result["reason"])
    return {"message": "Training started", "status": "running"}


@router.get("/status")
def status():
    return get_job_status()


@router.post("/infer")
def infer_endpoint(body: InferInput):
    if not body.instruction.strip():
        raise HTTPException(status_code=400, detail="instruction cannot be empty")
    return infer(body.instruction, body.input_text, body.use_finetuned)
