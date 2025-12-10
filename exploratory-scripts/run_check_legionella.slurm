#!/usr/bin/env bash
#SBATCH --job-name=check_legionella
#SBATCH --output=logs/check_legionella_mtx_%j.out
#SBATCH --error=logs/check_legionella_mtx_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=thomas.gaehtgens@univie.ac.at

source /lisc/project/dome/pollak/gaehtgens/Legionella-Project/exploratory-scripts/venv/bin/activate

python check-mtx-legionella-sandpiper.py