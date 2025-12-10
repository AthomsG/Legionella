#!/bin/bash
#SBATCH --job-name=leg_bac120
#SBATCH --output=/lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-processing/logs/leg_bac120_%j.out
#SBATCH --error=/lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-processing/logs/leg_bac120_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=thomas.gaehtgens@univie.ac.at

set -euo pipefail

#####################
# 1. Paths & setup  #
#####################

# Input genomes
GENOME_DIR="/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/fasta"
GENOME_EXT=".fna.gz"

OUT_BASE="/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/tree"

IDENT_DIR="${OUT_BASE}/gtdbtk_identify"
ALIGN_DIR="${OUT_BASE}/gtdbtk_align"
TREE_DIR="${OUT_BASE}/phylogeny"
LOG_DIR="${OUT_BASE}/logs"

mkdir -p "${OUT_BASE}" "${IDENT_DIR}" "${ALIGN_DIR}" "${TREE_DIR}" "${LOG_DIR}"

echo "[$(date)] Starting bac120 pipeline"
echo " Genomes:   ${GENOME_DIR}"
echo " Output:    ${OUT_BASE}"
echo " CPUS:      ${SLURM_CPUS_PER_TASK}"

###########################
# 2. GTDB-Tk: identify    #
###########################

# For running the bac120 HMMs on the genomes and identifying the bac120 genes

module load Conda
conda activate GTDBTk-2.5.2

echo "[$(date)] Running gtdbtk identify..."
gtdbtk identify \
  --genome_dir "${GENOME_DIR}" \
  --extension "${GENOME_EXT}" \
  --out_dir "${IDENT_DIR}" \
  --cpus "${SLURM_CPUS_PER_TASK}"

echo "[$(date)] gtdbtk identify done."

###########################
# 3. GTDB-Tk: align (MSA) #
###########################

echo "[$(date)] Running gtdbtk align..."
gtdbtk align \
  --identify_dir "${IDENT_DIR}" \
  --out_dir "${ALIGN_DIR}" \
  --cpus "${SLURM_CPUS_PER_TASK}" \
  --skip_gtdb_refs

echo "[$(date)] gtdbtk align done."

# GTDB-Tk v2.5.2 output
MSA_GZ="${ALIGN_DIR}/align/gtdbtk.bac120.user_msa.fasta.gz"
MSA="${ALIGN_DIR}/align/gtdbtk.bac120.user_msa.fasta"

if [[ ! -f "${MSA_GZ}" ]]; then
  echo "ERROR: Expected MSA file not found: ${MSA_GZ}"
  exit 1
fi

echo "[$(date)] Decompressing bac120 alignment..."
gunzip -c "${MSA_GZ}" > "${MSA}"

conda deactivate

###########################
# 4. IQ-TREE: tree build  #
###########################

module load IQ-TREE/3.0.1

cd "${TREE_DIR}"

echo "[$(date)] Running IQ-TREE on bac120 MSA..."

iqtree3 \
  -s "${MSA}" \
  -m MFP \
  -bb 1000 \
  -alrt 1000 \
  -nt "${SLURM_CPUS_PER_TASK}" \
  -pre legionella_bac120

echo "[$(date)] IQ-TREE finished."

echo "[$(date)] All done. Tree file should be:"
echo "  ${TREE_DIR}/legionella_bac120.treefile"