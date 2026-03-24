import httpx
from app.core.config import settings

TRAIN_URL = settings.TRAINING_SERVICE_URL


async def start_training() -> dict:
    async with httpx.AsyncClient() as client:
        r = await client.post(f"{TRAIN_URL}/api/v1/training/start", timeout=30.0)
        r.raise_for_status()
        return r.json()


async def get_status() -> dict:
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{TRAIN_URL}/api/v1/training/status", timeout=10.0)
        r.raise_for_status()
        return r.json()


async def infer(instruction: str, input_text: str, use_finetuned: bool) -> dict:
    async with httpx.AsyncClient() as client:
        r = await client.post(
            f"{TRAIN_URL}/api/v1/training/infer",
            json={"instruction": instruction, "input_text": input_text, "use_finetuned": use_finetuned},
            timeout=120.0,
        )
        r.raise_for_status()
        return r.json()
