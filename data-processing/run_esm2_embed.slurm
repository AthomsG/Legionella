#!/usr/bin/env bash
#SBATCH --job-name=esm2_embed
#SBATCH --output=logs/esm2_embed_%j.out
#SBATCH --error=logs/esm2_embed_%j.err
#SBATCH --partition=zen2_0512_l40sx2
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=07:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=thomas.gaehtgens@univie.ac.at

source /lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-processing/venv/bin/activate

python mmseqs2_cluster_esm2_embed.py
