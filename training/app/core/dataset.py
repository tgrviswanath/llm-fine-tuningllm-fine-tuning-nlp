"""
Dataset loader: downloads and formats the Alpaca instruction dataset.
Converts to prompt format: ### Instruction / ### Input / ### Response
"""
from datasets import load_dataset
from app.core.config import settings


PROMPT_TEMPLATE = """### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""


def format_sample(sample: dict) -> dict:
    text = PROMPT_TEMPLATE.format(
        instruction=sample.get("instruction", ""),
        input=sample.get("input", ""),
        output=sample.get("output", ""),
    )
    return {"text": text}


def load_train_dataset():
    ds = load_dataset(settings.DATASET_NAME, split="train")
    ds = ds.select(range(min(settings.MAX_SAMPLES, len(ds))))
    ds = ds.map(format_sample, remove_columns=ds.column_names)
    return ds
