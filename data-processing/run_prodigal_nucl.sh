#!/usr/bin/env bash

# Prodigal module on the HPC: https://wiki.lisc.univie.ac.at/software/programs/catalog/prodigal?s[]=prodigal
module load prodigal/2.6.3-GCCcore-13.3.0

IN_DIR="/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/fasta"
OUT_DIR="/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/prodigal"
TMP_DIR="/tmp/prodigal_${USER}_$$"

mkdir -p "${OUT_DIR}"
mkdir -p "${TMP_DIR}"

files=( "${IN_DIR}"/*.fna.gz )
total=${#files[@]}

echo "Found ${total} genomes. Starting Prodigal..."
echo

# progress bar
count=0
bar_width=40 

for fasta_gz in "${files[@]}"; do
    ((count++))

    base=$(basename "${fasta_gz}")
    genome_name="${base%.fna.gz}"

    tmp_fa="${TMP_DIR}/${genome_name}.tmp.fna"        
    aa_tmp="${TMP_DIR}/${genome_name}.genes.faa"      
    aa_final="${OUT_DIR}/${genome_name}.genes.faa.gz"  

    # genomoe temp file
    zcat "${fasta_gz}" > "${tmp_fa}"

    prodigal -i "${tmp_fa}" -a "${aa_tmp}" -p single > /dev/null 2>&1

    rm -f "${tmp_fa}"

    # compress gene amino acid and remove uncompressed
    gzip -c "${aa_tmp}" > "${aa_final}"
    rm -f "${aa_tmp}"

    done_width=$(( bar_width * count / total ))
    bar=$(printf "%${done_width}s" | tr ' ' '#')
    spaces=$(printf "%$((bar_width - done_width))s")
    printf "\r[%s%s] %d / %d" "$bar" "$spaces" "$count" "$total"
done

rm -rf "${TMP_DIR}"

echo
echo "Done."