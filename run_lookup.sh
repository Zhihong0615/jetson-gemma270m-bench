#!/usr/bin/env bash
# Measure Jetson Gemma-3-270M-it Q4_0 AR vs PLD (prompt-lookup / ngram-simple)
# on the same set of lookup-friendly and general prompts, with synchronized tegrastats VDD_IN.
# Must be run as root so tegrastats stops cleanly:
#   sudo env HOME="$HOME" bash ~/jetson-gemma270m-bench/run_lookup.sh
set -euo pipefail

WORK="${WORK:-$HOME/jetson_gemma_bench}"
OUT="$WORK/lookup_$(date +%Y%m%d_%H%M%S)"
LLAMA_DIR="$WORK/llama.cpp"
MODEL="${MODEL_PATH:-$WORK/gemma-3-270m-it-Q4_0.gguf}"
mkdir -p "$OUT"

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with: sudo env HOME=\"\$HOME\" bash $0" >&2
  exit 1
fi

export PATH="/usr/local/cuda-12.6/bin:/usr/local/cuda/bin:$PATH"
echo "=== [1/3] Ensure llama-lookup / llama-cli built ==="
cmake --build "$LLAMA_DIR/build" --target llama-cli -j"$(nproc)" >/dev/null
cmake --build "$LLAMA_DIR/build" --target llama-lookup -j"$(nproc)" >/dev/null 2>&1 || true

CLI="$LLAMA_DIR/build/bin/llama-cli"
LOOKUP="$LLAMA_DIR/build/bin/llama-lookup"
echo "CLI=$CLI" | tee "$OUT/info.txt"
[ -x "$LOOKUP" ] && echo "LOOKUP=$LOOKUP" | tee -a "$OUT/info.txt" || echo "LOOKUP=absent" | tee -a "$OUT/info.txt"
echo "=== EMC clock check ===" | tee -a "$OUT/info.txt"
cat /sys/kernel/debug/clk/emc/clk_rate 2>/dev/null | tee -a "$OUT/info.txt" || true

# Detect exact PLD flags supported by this build
HELP=$("$CLI" --help 2>&1 || true)
SPEC_ARGS=()
if [ -x "$LOOKUP" ]; then
  MODE="llama-lookup"
elif echo "$HELP" | grep -q -- '--spec-type'; then
  MODE="cli-spec-type"
  SPEC_ARGS=(--spec-type ngram-simple)
  if echo "$HELP" | grep -q -- '--spec-ngram-simple-size-n'; then
    SPEC_ARGS+=(--spec-ngram-simple-size-n 4)
  elif echo "$HELP" | grep -q -- '--spec-ngram-size-n'; then
    SPEC_ARGS+=(--spec-ngram-size-n 4)
  fi
  if echo "$HELP" | grep -q -- '--spec-ngram-simple-size-m'; then
    SPEC_ARGS+=(--spec-ngram-simple-size-m 3)
  elif echo "$HELP" | grep -q -- '--spec-ngram-size-m'; then
    SPEC_ARGS+=(--spec-ngram-size-m 3)
  fi
else
  echo "ERROR: Neither llama-lookup nor --spec-type found in $LLAMA_DIR" >&2
  exit 1
fi
echo "MODE=$MODE ARGS=${SPEC_ARGS[*]:-}" | tee -a "$OUT/info.txt"

# Build 4 representative deterministic prompts (coding, RAG/copy, QA, summarization)
python3 - "$OUT" <<'PY'
from pathlib import Path
import sys
out = Path(sys.argv[1])
prompts = {
    "rag": (
        "Answer the question strictly using the provided passage.\n"
        "Passage: The SpecWeave engine runs on an AMD Kria KV260 FPGA at 166.67 MHz with a 17.1 GB/s DDR4-2133 channel. "
        "It uses a 4-bit quantized transformer body and an INT8 language-model head with 262,144 rows. "
        "Each decoding pass streams one of K head partitions for all pending positions while issuing provisional tokens from a 16,384-row shortlist. "
        "A Commit Sequencing Unit tracks partition coverage and commits tokens strictly in order.\n"
        "Question: Summarize the engine configuration, hardware platform, clock frequency, memory channel, head precision, shortlist size, and commit unit in a structured bullet list."
    ),
    "code": (
        "Write a clean Python class RingBuffer supporting push(item), pop(), peek(), size(), is_full(), and clear(), "
        "then write a second class CoveredRingBuffer inheriting from RingBuffer that also tracks a 12-bit coverage mask per slot "
        "and exposes mark_partition(index, part_id), is_complete(index), and retire_prefix() with docstrings and unit tests."
    ),
    "qa": (
        "Explain the difference between autoregressive decoding, prompt lookup decoding, and cross-pass verification for small language models "
        "with large vocabularies on memory-bandwidth-bound edge accelerators. Cover bandwidth, compute, and latency trade-offs clearly."
    ),
    "summary": (
        "Summarize the following technical note in detail:\n"
        "Edge FPGAs with a single DDR channel spend most of their decoding time streaming model weights. "
        "When vocabulary sizes reach 128k to 262k entries, the output head dominates per-token memory traffic in compact models. "
        "Speculative decoding amortizes head reads within one pass, but still re-reads the entire head on the next pass. "
        "Spreading partition scans across passes eliminates repeated full-head reads and converts bandwidth demand into compute on the existing MAC array."
    ),
}
for k, v in prompts.items():
    (out / f"prompt_{k}.txt").write_text(v)
PY

run_one() {
  local mode_tag="$1" pname="$2" cmd_arr_name="$3"
  local -n cmd_ref="$cmd_arr_name"
  local tlog="$OUT/tegra_${mode_tag}_${pname}.log"
  local olog="$OUT/out_${mode_tag}_${pname}.log"
  tegrastats --interval 100 > "$tlog" 2>&1 &
  local tpid=$!
  sleep 0.5
  "${cmd_ref[@]}" > "$olog" 2>&1 || true
  sleep 0.5
  kill -TERM "$tpid" 2>/dev/null || true
  sleep 0.2
  kill -KILL "$tpid" 2>/dev/null || true
  wait "$tpid" 2>/dev/null || true
}

# For AR baseline, prefer llama-completion if present, else llama-cli --single-turn (no -no-cnv)
AR_BIN="$LLAMA_DIR/build/bin/llama-completion"
if [ -x "$AR_BIN" ]; then
  AR_EXTRA=(-no-cnv)
else
  AR_BIN="$CLI"
  if echo "$HELP" | grep -q -- '--single-turn'; then
    AR_EXTRA=(--single-turn)
  else
    AR_EXTRA=()
  fi
fi
echo "AR_BIN=$AR_BIN AR_EXTRA=${AR_EXTRA[*]:-}" | tee -a "$OUT/info.txt"

echo "=== [2/3] Running AR vs PLD (n=512, temp=0 greedy, -ngl 99) ==="
for pname in rag code qa summary; do
  pf="$OUT/prompt_${pname}.txt"
  echo "--- $pname: AR ---"
  CMD_AR=("$AR_BIN" -m "$MODEL" -ngl 99 -n 512 --temp 0 --no-display-prompt ${AR_EXTRA[@]+"${AR_EXTRA[@]}"} -f "$pf")
  run_one ar "$pname" CMD_AR

  echo "--- $pname: PLD ($MODE) ---"
  if [ "$MODE" = "llama-lookup" ]; then
    CMD_PLD=("$LOOKUP" -m "$MODEL" -ngl 99 -n 512 --temp 0 --spec-draft-n-max 3 -f "$pf")
  else
    CMD_PLD=("$AR_BIN" -m "$MODEL" -ngl 99 -n 512 --temp 0 --no-display-prompt ${AR_EXTRA[@]+"${AR_EXTRA[@]}"} "${SPEC_ARGS[@]}" -f "$pf")
  fi
  run_one pld "$pname" CMD_PLD
done

echo "=== [3/3] Summary ==="
python3 - "$OUT" <<'PY'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])

def parse_tegra(path):
    xs = [int(m)/1000.0 for m in re.findall(r"VDD_IN\s+(\d+)mW", path.read_text(errors="replace"))]
    if not xs: return None
    if len(xs) >= 10:
        k = len(xs)//10; xs = xs[k:-k]
    return sum(xs)/len(xs)

def parse_eval(path):
    txt = path.read_text(errors="replace")
    # Match llama-lookup ("decoded 512 tokens in 3.210 seconds, speed: 159.50 t/s")
    m = re.search(r"decoded\s+(\d+)\s+tokens\s+in\s+[\d.]+\s+s(?:econds)?,\s+speed:\s+([\d.]+)\s*t/s", txt, re.I)
    if m:
        return int(m.group(1)), float(m.group(2))
    # Match standard llama-cli ("eval time = ... / N tokens ... X tokens per second")
    m = re.search(r"(?<!prompt )eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*(?:tokens|runs).*?([\d.]+)\s*tokens per second", txt)
    if m:
        return int(m.group(1)), float(m.group(2))
    m = re.search(r"Generation:\s*([\d.]+)\s*t/s", txt)
    if m:
        return None, float(m.group(1))
    return None, None

def parse_draft(path):
    txt = path.read_text(errors="replace")
    parts = re.findall(r"(?:n_draft|drafted|accepted|n_accept|accept(?:ance)?(?:\s*rate)?)[^\n,]{0,30}", txt, re.I)
    return "; ".join(p.strip() for p in parts[:3])

def parse_emc_max(path):
    freqs = [int(x) for x in re.findall(r"EMC_FREQ\s+\d+%@(\d+)", path.read_text(errors="replace"))]
    return max(freqs) if freqs else None

rows = []
print("\n| Prompt | Mode | Decode tok/s | VDD_IN (W) | tok/J | Draft info |")
print("|---|---|---:|---:|---:|---|")
for pname in ["rag", "code", "qa", "summary"]:
    for mode in ["ar", "pld"]:
        toks, tps = parse_eval(out / f"out_{mode}_{pname}.log")
        w = parse_tegra(out / f"tegra_{mode}_{pname}.log")
        dr = parse_draft(out / f"out_{mode}_{pname}.log")
        tpj = (tps/w) if (tps and w) else None
        rows.append(dict(prompt=pname, mode=mode, tokens=toks, tok_s=tps, vdd_in_W=w, tok_per_J=tpj, draft=dr))
        emc = parse_emc_max(out / f"tegra_{mode}_{pname}.log")
        extra = f"{dr} (EMCmax={emc}MHz)" if emc else dr
        print(f"| {pname} | {mode} | {f'{tps:.2f}' if tps else 'ERR'} | {f'{w:.2f}' if w else 'n/a'} | {f'{tpj:.2f}' if tpj else 'n/a'} | {extra} |")
        if tps is None:
            tail = (out / f"out_{mode}_{pname}.log").read_text(errors="replace")[-300:].replace("\n", " | ")
            print(f"  [ERR tail {mode}/{pname}]: {tail}")

for mode in ["ar", "pld"]:
    sub = [r for r in rows if r["mode"] == mode and r["tok_s"] and r["vdd_in_W"]]
    if sub:
        mt = sum(r["tok_s"] for r in sub)/len(sub)
        mw = sum(r["vdd_in_W"] for r in sub)/len(sub)
        print(f"\nMean [{mode.upper()}]: {mt:.2f} tok/s, {mw:.2f} W (VDD_IN), {mt/mw:.2f} tok/J")

(out / "lookup_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print(f"\nSaved: {out / 'lookup_summary.json'}")
PY
echo "=== DONE ==="
