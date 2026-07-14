# ROCm LLM Benchmark – AMD Radeon AI PRO R9700

Reproducible benchmark suite for testing local LLM inference performance 
on AMD's RDNA 4 architecture (AI PRO R9700, 32GB GDDR6) using the ROCm/HIP 
compute stack.

## Goals
- Verify GPU detection and ROCm/PyTorch compatibility
- Benchmark raw compute (matrix multiplication) across precision levels
- Measure real-world LLM inference speed (tokens/sec) across model sizes:
  Phi-2 (2.7B) → Mistral/Llama-2 (7B) → Llama-2 (13B) → Qwen2.5/Yi (30-34B, quantized)
- Document memory usage and quantization tradeoffs (fp16 / int8 / GGUF Q4)
- Provide clean, shareable benchmark data as feedback to AMD

## Hardware
- GPU: AMD Radeon AI PRO R9700 (Navi 48, RDNA 4, 32GB GDDR6)
- Platform: AUP Learning Cloud (JupyterHub)

## Stack
ROCm · PyTorch · Transformers · Accelerate · llama.cpp (HIP backend)
