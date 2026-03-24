from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.core.service import start_training, get_status, infer
import httpx

router = APIRouter(prefix="/api/v1", tags=["fine-tuning"])


class InferInput(BaseModel):
    instruction: str
    input_text: str = ""
    use_finetuned: bool = False


def _handle(e: Exception):
    if isinstance(e, httpx.ConnectError):
        raise HTTPException(status_code=503, detail="Training service unavailable")
    if isinstance(e, httpx.HTTPStatusError):
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text)
    raise HTTPException(status_code=500, detail=str(e))


@router.post("/training/start")
async def start():
    try:
        return await start_training()
    except Exception as e:
        _handle(e)


@router.get("/training/status")
async def status():
    try:
        return await get_status()
    except Exception as e:
        _handle(e)


@router.post("/infer")
async def infer_endpoint(body: InferInput):
    try:
        return await infer(body.instruction, body.input_text, body.use_finetuned)
    except Exception as e:
        _handle(e)
