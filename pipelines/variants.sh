#!/usr/bin/env bash
# Germline variant calling with standard tools, scored against Genome in a Bottle.
# Same region and reads as notebook 03, so you can compare with the hand-written caller.
# Run:  pixi run -e cli variants
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/pipelines/variants; mkdir -p "$out"
get() { python -c "from seqlab import data; print(data.fetch('$1'))" | tail -n 1; }
bam=$(get na12878_bam); ref=$(get na12878_ref); truth=$(get na12878_truth); bed=$(get na12878_bed)

echo "== 1. Prepare the reference"
[ -e "$out/ref.fa" ] || gzip -dc "$ref" > "$out/ref.fa"
[ -e "$out/ref.fa.fai" ] || samtools faidx "$out/ref.fa"
[ -e "$out/ref.fa.bwt" ] || bwa index "$out/ref.fa" 2> "$out/bwa_index.log"

echo "== 2. Take the raw reads out of the BAM and align them again"
samtools collate -Ou "$bam" "$out/tmp" | samtools fastq -1 "$out/1.fq.gz" -2 "$out/2.fq.gz" -0 /dev/null -s /dev/null -n - 2> /dev/null
bwa mem -t 2 -R '@RG\tID:1\tSM:NA12878' "$out/ref.fa" "$out/1.fq.gz" "$out/2.fq.gz" 2> "$out/bwa.log" \
  | samtools fixmate -m -u - - | samtools sort -u - | samtools markdup - "$out/aligned.bam"
samtools index "$out/aligned.bam"

echo "== 3. Genotype likelihoods, then calls (the Bayesian model of notebook 03)"
bcftools mpileup -f "$out/ref.fa" -q 20 -Q 13 -r chr20:10000001-10100000 -a AD,DP "$out/aligned.bam" -Ou 2> "$out/mpileup.log" \
  | bcftools call -mv -Ou | bcftools norm -f "$out/ref.fa" -Ou 2> /dev/null | bcftools filter -i 'QUAL>=20' -Oz -o "$out/calls.vcf.gz"
bcftools index -f "$out/calls.vcf.gz"

echo "== 4. Compare with the truth inside the high-confidence regions"
bcftools norm -f "$out/ref.fa" -Oz -o "$out/truth.vcf.gz" "$truth" 2> /dev/null; bcftools index -f "$out/truth.vcf.gz"
for t in snps indels; do
  bcftools view -v $t -T "$bed" -Oz -o "$out/c_$t.vcf.gz" "$out/calls.vcf.gz"; bcftools index -f "$out/c_$t.vcf.gz"
  bcftools view -v $t -T "$bed" -Oz -o "$out/t_$t.vcf.gz" "$out/truth.vcf.gz"; bcftools index -f "$out/t_$t.vcf.gz"
  bcftools isec -p "$out/isec_$t" "$out/c_$t.vcf.gz" "$out/t_$t.vcf.gz"
  n() { grep -vc '^#' "$out/isec_$t/$1" || true; }
  echo "$t: true positives $(n 0002.vcf), false positives $(n 0000.vcf), missed $(n 0001.vcf)"
done
echo "Files are in $out"
