#!/usr/bin/env bash
# ChIP-seq with standard tools: trim -> align -> remove duplicates -> call peaks.
# Data: yeast Spt5 ChIP and input, 100,000 read pairs each. Spt5 travels with polymerase,
# so expect broad enrichment over transcribed genes, not sharp peaks.
# Run:  pixi run -e cli chipseq
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/pipelines/chipseq; mkdir -p "$out"
get() { python -c "from seqlab import data; print(data.fetch('$1'))" | tail -n 1; }
genome=$(get yeast_genome)

echo "== 1. Build the FM-index of the genome"
[ -e "$out/genome.1.bt2" ] || bowtie2-build --threads 2 -q "$genome" "$out/genome"

for s in ip input; do
  r1=$(get "spt5_${s}_r1"); r2=$(get "spt5_${s}_r2")
  echo "== 2. $s: trim, align, mark duplicates"
  fastp -i "$r1" -I "$r2" -o "$out/$s.1.fq.gz" -O "$out/$s.2.fq.gz" --html "$out/$s.fastp.html" --json "$out/$s.fastp.json" 2> "$out/$s.fastp.log"
  # bowtie2 writes mates together, which is what fixmate needs
  bowtie2 -p 2 --no-mixed --no-discordant -X 1000 -x "$out/genome" -1 "$out/$s.1.fq.gz" -2 "$out/$s.2.fq.gz" 2> "$out/$s.bowtie2.log" \
    | samtools fixmate -m -u - - | samtools sort -u - | samtools markdup - "$out/$s.marked.bam"
  echo "== 3. $s: keep confident pairs (MAPQ 20 or more, no duplicates)"
  samtools view -b -q 20 -f 2 -F 1024 -o "$out/$s.bam" "$out/$s.marked.bam"
  samtools index "$out/$s.bam"
  tail -n 1 "$out/$s.bowtie2.log"; echo "   usable reads: $(samtools view -c "$out/$s.bam")"
done

echo "== 4. Call broad domains against input (local Poisson background, notebook 10)"
macs3 callpeak -t "$out/ip.bam" -c "$out/input.bam" -f BAMPE -g 1.2e7 -n spt5 --outdir "$out/macs3" \
      --broad --broad-cutoff 0.1 -B 2> "$out/macs3.log"
echo "domains called: $(wc -l < "$out/macs3/spt5_peaks.broadPeak")"
sort -k9,9gr "$out/macs3/spt5_peaks.broadPeak" | awk 'NR<=5' | cut -f 1-3,7,9
echo "Files are in $out. Load the .bdg and .bam files in IGV to look at them."
