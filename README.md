# jetson-gemma270m-bench

Self-contained `llama.cpp` (CUDA `sm_87`) benchmark for `gemma-3-270m-it-Q4_0.gguf` on Jetson Orin Nano with synchronized `tegrastats` (`VDD_IN`) power sampling.

## Run

```bash
git clone https://github.com/Zhihong0615/jetson-gemma270m-bench.git
bash jetson-gemma270m-bench/run.sh
```

If Hugging Face is slow, prefix with `HF_ENDPOINT=https://hf-mirror.com`.
