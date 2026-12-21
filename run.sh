#!/usr/bin/env bash
# Self-contained Gemma-3-270M-it (Q4_0 body + Q8_0 tied output head) benchmark
# for Jetson Orin Nano (CUDA 12.6, sm_87) with synchronized tegrastats VDD_IN power.
# Power boundary: VDD_IN (entire Jetson module input, entire module input via INA3221).
# Also logs VDD_CPU_GPU_CV separately for reference only.
#
# Usage:
#   bash jetson_gemma270m_bench.sh
# Optional env vars:
#   WORK=~/jetson_gemma_bench
#   MODEL_PATH=/path/to/gemma-3-270m-it-Q4_0.gguf
#   HF_ENDPOINT=https://hf-mirror.com   # set if HuggingFace direct is slow
#   SUDO_PASS=""                        # leave empty; script runs sudo interactively if needed for jetson_clocks/tegrastats
#   DO_CLOCKS=0                         # set 1 to run `sudo jetson_clocks` (does NOT change nvpmodel)
#   REPS=15                             # repetitions per timed power window (~15-30 s sustained)

set -euo pipefail

WORK="${WORK:-$HOME/jetson_gemma_bench}"
OUT="$WORK/results_$(date +%Y%m%d_%H%M%S)"
HF_EP="${HF_ENDPOINT:-https://huggingface.co}"
REPS="${REPS:-15}"
DO_CLOCKS="${DO_CLOCKS:-0}"
mkdir -p "$WORK" "$OUT"

echo "=== [1/5] System info ===" | tee "$OUT/sysinfo.txt"
{
  date -u
  uname -a
  cat /etc/nv_tegra_release 2>/dev/null || true
  cat /proc/device-tree/model 2>/dev/null | tr '\0' '\n' || true
  /usr/local/cuda/bin/nvcc --version 2>/dev/null || /usr/local/cuda-12.6/bin/nvcc --version 2>/dev/null || true
  nvpmodel -q 2>/dev/null || true
  free -h
  df -h "$WORK"
} | tee -a "$OUT/sysinfo.txt"

if [ "$DO_CLOCKS" = "1" ]; then
  echo "Locking clocks via sudo jetson_clocks..."
  sudo jetson_clocks || true
fi

# Check tegrastats availability (works without sudo on most JetPack 6 setups; fallback with sudo if needed)
TEGRA_CMD="tegrastats"
if ! command -v tegrastats >/dev/null 2>&1; then
  echo "ERROR: tegrastats not found on PATH" >&2
  exit 1
fi
if ! timeout 1 tegrastats --interval 200 >/dev/null 2>&1; then
  echo "tegrastats needs sudo privileges; will invoke with sudo -n / sudo."
  TEGRA_CMD="sudo tegrastats"
fi

echo "=== [2/5] Build llama.cpp (CUDA sm_87) ==="
export PATH="/usr/local/cuda-12.6/bin:/usr/local/cuda/bin:$PATH"
LLAMA_DIR="$WORK/llama.cpp"
if [ ! -x "$LLAMA_DIR/build/bin/llama-bench" ]; then
  if [ ! -d "$LLAMA_DIR" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  fi
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA_DIR/build" --target llama-bench llama-cli -j"$(nproc)"
fi
LLAMA_BENCH="$LLAMA_DIR/build/bin/llama-bench"
LLAMA_SHA=$(git -C "$LLAMA_DIR" rev-parse HEAD 2>/dev/null || echo "unknown")
echo "llama.cpp commit: $LLAMA_SHA" | tee "$OUT/llama_commit.txt"

echo "=== [3/5] Locate/download Gemma-3-270M-it Q4_0 GGUF ==="
MODEL="${MODEL_PATH:-$WORK/gemma-3-270m-it-Q4_0.gguf}"
if [ ! -s "$MODEL" ]; then
  echo "Downloading gemma-3-270m-it-Q4_0.gguf from $HF_EP ..."
  if ! curl -fL --retry 3 -C - -o "$MODEL" \
      "$HF_EP/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q4_0.gguf"; then
    echo "Fallback to bartowski mirror..."
    curl -fL --retry 3 -C - -o "$MODEL" \
      "$HF_EP/bartowski/google_gemma-3-270m-it-GGUF/resolve/main/google_gemma-3-270m-it-Q4_0.gguf"
  fi
fi
ls -lh "$MODEL" | tee "$OUT/model_info.txt"
sha256sum "$MODEL" | tee -a "$OUT/model_info.txt"

echo "=== [4/5] Run benchmarks with synchronized tegrastats (VDD_IN) ==="
run_phase() {
  local name="$1"; shift
  echo "--- Phase: $name ---"
  local tlog="$OUT/tegra_${name}.log"
  local jout="$OUT/bench_${name}.json"
  $TEGRA_CMD --interval 100 --logfile "$tlog" >/dev/null 2>&1 &
  local tpid=$!
  sleep 1
  if [ "$1" = "__IDLE__" ]; then
    sleep 10
  else
    "$@" -o json > "$jout" 2> "$OUT/bench_${name}.stderr"
  fi
  sleep 1
  if [ "$TEGRA_CMD" = "sudo tegrastats" ]; then sudo kill -TERM "$tpid" 2>/dev/null || sudo pkill -TERM -x tegrastats 2>/dev/null || true; else kill -TERM "$tpid" 2>/dev/null || true; fi
  wait "$tpid" 2>/dev/null || true
}

# Warmup (not timed)
echo "Warmup..."
"$LLAMA_BENCH" -m "$MODEL" -ngl 99 -p 128 -n 64 -r 2 >/dev/null 2>&1

# Idle baseline
run_phase idle __IDLE__

# Prefill (pp64, pp128, pp512) — matches baseline edge device Table II (pp128) and context range
run_phase pp64  "$LLAMA_BENCH" -m "$MODEL" -ngl 99 -p 64  -n 0   -r "$((REPS * 3))"
run_phase pp128 "$LLAMA_BENCH" -m "$MODEL" -ngl 99 -p 128 -n 0   -r "$((REPS * 2))"
run_phase pp512 "$LLAMA_BENCH" -m "$MODEL" -ngl 99 -p 512 -n 0   -r "$REPS"

# Decode (tg128, tg256) — sustained GPU decode window for clean VDD_IN average
run_phase tg128 "$LLAMA_BENCH" -m "$MODEL" -ngl 99 -p 0   -n 128 -r "$REPS"
run_phase tg256 "$LLAMA_BENCH" -m "$MODEL" -ngl 99 -p 0   -n 256 -r "$((REPS > 8 ? REPS / 2 : 5))"

# Combined realistic turn (p=128, n=256)
run_phase p128_tg256 "$LLAMA_BENCH" -m "$MODEL" -ngl 99 -p 128 -n 256 -r 8

echo "=== [5/5] Summarize results ==="
python3 - "$OUT" "$LLAMA_SHA" <<'PY'
import json, re, sys
from pathlib import Path

out = Path(sys.argv[1])
llama_sha = sys.argv[2]

def parse_tegra(path):
    vdd_in, vdd_cg = [], []
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        m_in = re.search(r"VDD_IN\s+(\d+)mW(?:/\d+mW)?", line)
        if m_in:
            vdd_in.append(int(m_in.group(1)) / 1000.0)
        m_cg = re.search(r"VDD_CPU_GPU_CV\s+(\d+)mW(?:/\d+mW)?", line)
        if m_cg:
            vdd_cg.append(int(m_cg.group(1)) / 1000.0)
    if not vdd_in:
        return None
    # Trim first/last 10% (sleep padding before/after bench)
    def trim_mean(xs):
        if len(xs) >= 10:
            k = len(xs) // 10
            xs = xs[k:-k]
        return sum(xs) / len(xs)
    return {
        "samples": len(vdd_in),
        "VDD_IN_W_mean": round(trim_mean(vdd_in), 3),
        "VDD_IN_W_all_mean": round(sum(vdd_in)/len(vdd_in), 3),
        "VDD_IN_W_max": round(max(vdd_in), 3),
        "VDD_CPU_GPU_CV_W_mean": round(trim_mean(vdd_cg), 3) if vdd_cg else None,
    }

summary = {
    "device": "Jetson Orin Nano",
    "llama_cpp_commit": llama_sha,
    "power_boundary": "VDD_IN (entire Jetson module input via INA3221 / tegrastats)",
    "idle": parse_tegra(out / "tegra_idle.log"),
    "phases": {},
}

print("\n| Phase | n_prompt | n_gen | tok/s (avg ± std) | VDD_IN (W) | tok/J (VDD_IN) | VDD_CPU_GPU_CV (W) |")
print("|---|---:|---:|---:|---:|---:|---:|")
for phase in ["pp64", "pp128", "pp512", "tg128", "tg256", "p128_tg256"]:
    jfile = out / f"bench_{phase}.json"
    if not jfile.exists():
        continue
    data = json.loads(jfile.read_text())
    pwr = parse_tegra(out / f"tegra_{phase}.log")
    summary["phases"][phase] = {"bench": data, "power": pwr}
    w_in = pwr["VDD_IN_W_mean"] if pwr else None
    w_cg = pwr["VDD_CPU_GPU_CV_W_mean"] if pwr else None
    for row in data:
        tps = row.get("avg_ts", 0.0)
        std = row.get("stddev_ts", 0.0)
        tpj = (tps / w_in) if (w_in and w_in > 0) else None
        print(f"| {phase} | {row.get('n_prompt')} | {row.get('n_gen')} | {tps:.2f} ± {std:.2f} | "
              f"{f'{w_in:.2f}' if w_in else 'n/a'} | {f'{tpj:.2f}' if tpj else 'n/a'} | "
              f"{f'{w_cg:.2f}' if w_cg else 'n/a'} |")

(out / "jetson_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"\nSaved summary: {out / 'jetson_summary.json'}")
PY

tar -czf "$OUT.tgz" -C "$WORK" "$(basename "$OUT")"
echo "=== DONE ==="
echo "Result tarball: $OUT.tgz"
echo "Paste $OUT/jetson_summary.json (and $OUT/sysinfo.txt) back to update Table II."
