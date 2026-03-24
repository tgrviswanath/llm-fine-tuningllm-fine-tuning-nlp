from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    SERVICE_NAME: str = "LLM Fine-Tuning Training Service"
    SERVICE_VERSION: str = "1.0.0"
    SERVICE_PORT: int = 8001
    BASE_MODEL: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    DATASET_NAME: str = "tatsu-lab/alpaca"
    MAX_SAMPLES: int = 500
    OUTPUT_DIR: str = "./outputs"
    LORA_R: int = 8
    LORA_ALPHA: int = 16
    LORA_DROPOUT: float = 0.05
    NUM_EPOCHS: int = 1
    BATCH_SIZE: int = 4
    LEARNING_RATE: float = 2e-4
    OLLAMA_MODEL: str = "llama3.2"
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    class Config:
        env_file = ".env"


settings = Settings()
