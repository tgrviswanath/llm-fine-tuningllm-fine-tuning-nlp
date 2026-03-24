"""
QLoRA fine-tuning pipeline using PEFT + TRL SFTTrainer.
Uses TinyLlama-1.1B by default — runs on CPU (slow) or GPU (fast).
Bitsandbytes 4-bit quantization enabled when GPU is available.
"""
import os
import json
import threading
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer
from app.core.dataset import load_train_dataset
from app.core.config import settings

# ── Job state (in-memory) ──────────────────────────────────────────────────
_job: dict = {
    "status": "idle",       # idle | running | completed | failed
    "progress": 0,
    "current_epoch": 0,
    "total_epochs": 0,
    "loss_history": [],
    "metrics": {},
    "error": "",
    "model_path": "",
}
_lock = threading.Lock()


def get_job_status() -> dict:
    with _lock:
        return dict(_job)


def _update(patch: dict):
    with _lock:
        _job.update(patch)


# ── Custom callback to track loss ─────────────────────────────────────────
from transformers import TrainerCallback


class ProgressCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            _update({
                "progress": int((state.global_step / max(state.max_steps, 1)) * 100),
                "current_epoch": round(state.epoch or 0, 2),
                "loss_history": _job["loss_history"] + [{
                    "step": state.global_step,
                    "loss": round(logs["loss"], 4),
                }],
            })


# ── Fine-tuning entry point ────────────────────────────────────────────────
def _run_training():
    try:
        _update({"status": "running", "progress": 0, "loss_history": [],
                 "error": "", "metrics": {}})

        use_gpu = torch.cuda.is_available()

        # 4-bit quantization config (GPU only)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        ) if use_gpu else None

        _update({"progress": 5})

        tokenizer = AutoTokenizer.from_pretrained(settings.BASE_MODEL, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            settings.BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto" if use_gpu else "cpu",
            trust_remote_code=True,
        )

        _update({"progress": 20})

        # LoRA config
        lora_config = LoraConfig(
            r=settings.LORA_R,
            lora_alpha=settings.LORA_ALPHA,
            lora_dropout=settings.LORA_DROPOUT,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "v_proj"],
        )
        model = get_peft_model(model, lora_config)

        trainable, total = model.get_nb_trainable_parameters()
        _update({
            "progress": 25,
            "metrics": {
                "trainable_params": trainable,
                "total_params": total,
                "trainable_pct": round(trainable / total * 100, 4),
                "base_model": settings.BASE_MODEL,
                "device": "GPU" if use_gpu else "CPU",
            },
        })

        dataset = load_train_dataset()
        _update({"progress": 30, "total_epochs": settings.NUM_EPOCHS})

        output_dir = os.path.abspath(settings.OUTPUT_DIR)
        os.makedirs(output_dir, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=settings.NUM_EPOCHS,
            per_device_train_batch_size=settings.BATCH_SIZE,
            gradient_accumulation_steps=4,
            learning_rate=settings.LEARNING_RATE,
            fp16=use_gpu,
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
            dataloader_num_workers=0,
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=512,
            args=training_args,
            callbacks=[ProgressCallback()],
        )

        trainer.train()

        # Save adapter weights
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        # Save metrics
        metrics = trainer.state.log_history
        final_loss = next(
            (m["loss"] for m in reversed(metrics) if "loss" in m), None
        )

        _update({
            "status": "completed",
            "progress": 100,
            "model_path": output_dir,
            "metrics": {
                **_job["metrics"],
                "final_loss": round(final_loss, 4) if final_loss else None,
                "total_steps": trainer.state.global_step,
                "samples_trained": settings.MAX_SAMPLES,
            },
        })

    except Exception as e:
        _update({"status": "failed", "error": str(e)})


def start_training() -> dict:
    with _lock:
        if _job["status"] == "running":
            return {"started": False, "reason": "Training already in progress"}
        _job["status"] = "running"

    thread = threading.Thread(target=_run_training, daemon=True)
    thread.start()
    return {"started": True}
