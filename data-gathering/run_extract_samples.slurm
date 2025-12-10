#!/usr/bin/env bash
#SBATCH --job-name=legionella_sandpiper
#SBATCH --output=logs/legionella_sandpiper_%j.out
#SBATCH --error=logs/legionella_sandpiper_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=thomas.gaehtgens@univie.ac.at

source /lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-gathering/venv/bin/activate

python gather-legionella-sandpiper.py