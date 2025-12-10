#!/bin/bash
#SBATCH --job-name=effector_mapping
#SBATCH --output=/lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-processing/logs/effector_mapping.%j.out
#SBATCH --error=/lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-processing/logs/effector_mapping.%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=thomas.gaehtgens@univie.ac.at

set -euo pipefail

module load DIAMOND/2.1.16-GCC-14.3.0

EFFECTORS="/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/effectors/MORE_effectors_from_papers.faa"
PRODIGAL="/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/prodigal"

# Where to put final TSVs
OUTDIR="/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/diamond"
mkdir -p "$OUTDIR"

# Where to put DIAMOND DBs and temporary FASTAs
DBDIR="/lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-processing/diamond-dbs"
mkdir -p "$DBDIR"

echo "Output directory: $OUTDIR"
echo "DIAMOND DB directory: $DBDIR"

for faa in ${PRODIGAL}/*.faa.gz; do
    base=$(basename "$faa" .faa.gz)

    echo "Processing $base"

    # 1. Decompress Prodigal proteins to temp file inside DBDIR
    tmp_faa="${DBDIR}/${base}.tmp.faa"
    zcat "$faa" > "$tmp_faa"

    # 2. Build DIAMOND database in DBDIR
    db_path="${DBDIR}/${base}.dmnd"
    diamond makedb --in "$tmp_faa" -d "$db_path"

    # 3. Run DIAMOND blastp, TSV goes to OUTDIR
    diamond blastp \
        -q "$EFFECTORS" \
        -d "$db_path" \
        -o "${OUTDIR}/${base}.tsv" \
        -f 6 qseqid sseqid pident length qlen slen evalue bitscore \
        --max-target-seqs 1 \
        --threads 16

    # 4. Remove temp FASTA (DB kept for reuse)
    rm "$tmp_faa"
    rm "${db_path}"

done

echo "All done."