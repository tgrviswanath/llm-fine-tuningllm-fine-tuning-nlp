Sample files:
  test_prompts.txt  - 10 instruction-format prompts for testing the fine-tuned model

Usage:
  1. Start fine-tuning from the Training Dashboard tab
  2. Wait for training to complete (watch the loss curve)
  3. Switch to the Test Model tab
  4. Paste any instruction from test_prompts.txt into the Instruction field
  5. Toggle between Ollama base model and fine-tuned model to compare responses

Training config reminder:
  Base model:  TinyLlama/TinyLlama-1.1B-Chat-v1.0
  Method:      QLoRA (4-bit on GPU, CPU fallback)
  Dataset:     Alpaca (500 samples)
  Epochs:      1
  Output:      training/outputs/

Note: Fine-tuned model responses will be in Alpaca instruction-following format.
