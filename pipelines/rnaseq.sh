#!/usr/bin/env bash
# Bulk RNA-seq with standard tools: trim -> quantify -> count table.
# Data: 50,000 yeast read pairs (GSE110004), quantified on chromosome I transcripts.
# Run:  pixi run -e cli rnaseq
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/pipelines/rnaseq; mkdir -p "$out"
get() { python -c "from seqlab import data; print(data.fetch('$1'))" | tail -n 1; }

r1=$(get yeast_rnaseq_r1); r2=$(get yeast_rnaseq_r2); tx=$(get yeast_transcripts)

echo "== 1. Adapter and quality trimming (notebook 02, section 3)"
fastp -i "$r1" -I "$r2" -o "$out/r1.fq.gz" -O "$out/r2.fq.gz" \
      --detect_adapter_for_pe --html "$out/fastp.html" --json "$out/fastp.json" 2> "$out/fastp.log"

echo "== 2. Index the transcripts (k-mers, as in notebook 02, section 5)"
salmon index -t "$tx" -i "$out/index" -k 25 > "$out/index.log" 2>&1

echo "== 3. Quantify with EM (notebook 08); -l A detects the strandedness"
salmon quant -i "$out/index" -l A -1 "$out/r1.fq.gz" -2 "$out/r2.fq.gz" \
      -o "$out/quant" -p 2 > "$out/quant.log" 2>&1

echo "== Results"
python - "$out" <<'PY'
import json, sys
import pandas as pd
o = sys.argv[1]
f = json.load(open(f"{o}/fastp.json"))["summary"]
lib = json.load(open(f"{o}/quant/lib_format_counts.json"))
meta = json.load(open(f"{o}/quant/aux_info/meta_info.json"))
print(f"reads before/after trimming: {f['before_filtering']['total_reads']:,} / {f['after_filtering']['total_reads']:,}")
print(f"library type: {lib['expected_format']} (ISR = inward, stranded, read 1 antisense)")
print(f"mapping rate to chr I transcripts: {meta['percent_mapped']:.1f}%")
print(pd.read_csv(f"{o}/quant/quant.sf", sep="\t").sort_values("TPM", ascending=False).head(8).to_string(index=False))
PY
echo "Files are in $out"
