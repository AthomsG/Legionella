#!/usr/bin/env bash

# Load MMseqs2 module on the HPC
module load MMseqs2/18-8cc5c-gompi-2025b

IN_DIR="/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/prodigal"
OUT_DIR="/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/mmseqs2"
TMP_DIR="/tmp/mmseqs2_${USER}_$$"

# MMseqs2 clustering parameters (tight clustering)
MIN_SEQ_ID=0.9    # 90% sequence identity
COVERAGE=0.8      # 80% coverage
COV_MODE=1        # coverage of query and target
THREADS=8

mkdir -p "${OUT_DIR}"
mkdir -p "${TMP_DIR}"

# Concatenate all gene sequences into one file
COMBINED_GENES="${OUT_DIR}/all_genes.faa"
echo "Concatenating all gene sequences..."

> "${COMBINED_GENES}"  # clear file if exists

files=( "${IN_DIR}"/*.genes.faa.gz )
total=${#files[@]}

echo "Found ${total} gene files. Concatenating..."
echo

count=0
bar_width=40   # length of progress bar

for genes_gz in "${files[@]}"; do
    ((count++))
    zcat "${genes_gz}" >> "${COMBINED_GENES}"
    
    # ---- progress bar ----
    done_width=$(( bar_width * count / total ))
    bar=$(printf "%${done_width}s" | tr ' ' '#')
    spaces=$(printf "%$((bar_width - done_width))s")
    printf "\r[%s%s] %d / %d" "$bar" "$spaces" "$count" "$total"
done

echo
echo "Concatenation complete. Starting MMseqs2 clustering..."
echo

# MMseqs2 database and clustering
DB="${OUT_DIR}/genesDB"
CLUSTER_DB="${OUT_DIR}/clusterDB"
CLUSTER_TSV="${OUT_DIR}/clusters.tsv"
REP_SEQ="${OUT_DIR}/representative_sequences.fasta"

# Create MMseqs2 database
echo "Creating MMseqs2 database..."
mmseqs createdb "${COMBINED_GENES}" "${DB}"

# Cluster with tight parameters
# --min-seq-id: sequence identity threshold
# -c: coverage threshold
# --cov-mode 1: coverage of query and target
echo "Clustering sequences (tight clustering: ${MIN_SEQ_ID} identity, ${COVERAGE} coverage)..."
mmseqs cluster "${DB}" "${CLUSTER_DB}" "${TMP_DIR}" \
    --min-seq-id ${MIN_SEQ_ID} \
    -c ${COVERAGE} \
    --cov-mode ${COV_MODE} \
    --threads ${THREADS}

# Create TSV output
echo "Generating cluster TSV..."
mmseqs createtsv "${DB}" "${DB}" "${CLUSTER_DB}" "${CLUSTER_TSV}"

# Extract representative sequences
echo "Extracting representative sequences..."
mmseqs result2repseq "${DB}" "${CLUSTER_DB}" "${OUT_DIR}/repSeqDB"
mmseqs result2flat "${DB}" "${DB}" "${OUT_DIR}/repSeqDB" "${REP_SEQ}"

# Compress outputs
echo "Compressing outputs..."
gzip -f "${COMBINED_GENES}"
gzip -f "${CLUSTER_TSV}"

# Clean up temporary files
echo "Cleaning up temporary files..."
rm -rf "${TMP_DIR}"

echo
echo "Done. Results saved in ${OUT_DIR}"
echo "  - Cluster assignments: ${CLUSTER_TSV}.gz"
echo "  - Representative sequences: ${REP_SEQ}"
