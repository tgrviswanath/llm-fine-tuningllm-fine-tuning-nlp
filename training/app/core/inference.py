"""
Inference: run the fine-tuned model or fall back to Ollama base model.
"""
import os
import torch
import ollama
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from app.core.config import settings
from app.core.trainer import get_job_status

_ft_model = None
_ft_tokenizer = None


def _load_finetuned():
    global _ft_model, _ft_tokenizer
    if _ft_model is None:
        output_dir = os.path.abspath(settings.OUTPUT_DIR)
        _ft_tokenizer = AutoTokenizer.from_pretrained(output_dir)
        base = AutoModelForCausalLM.from_pretrained(
            settings.BASE_MODEL,
            device_map="auto" if torch.cuda.is_available() else "cpu",
            trust_remote_code=True,
        )
        _ft_model = PeftModel.from_pretrained(base, output_dir)
        _ft_model.eval()


def infer_finetuned(prompt: str, max_new_tokens: int = 200) -> str:
    _load_finetuned()
    inputs = _ft_tokenizer(prompt, return_tensors="pt").to(_ft_model.device)
    with torch.no_grad():
        output = _ft_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=_ft_tokenizer.eos_token_id,
        )
    decoded = _ft_tokenizer.decode(output[0], skip_special_tokens=True)
    # Strip the prompt prefix
    return decoded[len(prompt):].strip()


def infer_ollama(prompt: str) -> str:
    response = ollama.chat(
        model=settings.OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"].strip()


def infer(instruction: str, input_text: str = "", use_finetuned: bool = False) -> dict:
    prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
    status = get_job_status()

    if use_finetuned and status["status"] == "completed":
        try:
            answer = infer_finetuned(prompt)
            source = "fine-tuned"
        except Exception as e:
            answer = f"Fine-tuned model error: {e}"
            source = "error"
    else:
        try:
            answer = infer_ollama(prompt)
            source = "ollama-base"
        except Exception as e:
            answer = f"Ollama unavailable: {e}"
            source = "error"

    return {"answer": answer, "source": source, "prompt": prompt}
