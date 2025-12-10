import pandas as pd
import matplotlib.pyplot as plt
import gzip
from pathlib import Path
from tqdm import tqdm

# File paths
FASTA_DIR = "/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/fasta"
SIMILARITY_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/effector_metrics.similarity.tsv"
COVERAGE_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/effector_metrics.coverage.tsv"
EVALUE_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/effector_metrics.evalue.tsv"
OUTPUT_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/analysis/phylo-tree/plots/genome_len_vs_neffectors.pdf"

# Thresholds
DEFAULT_MIN_SIMILARITY = 90.0
DEFAULT_MIN_COVERAGE = 80.0
DEFAULT_MAX_EVALUE = 1e-30

def get_genome_length(fasta_path):
    """Calculate total genome length from FASTA file"""
    total_length = 0
    with gzip.open(fasta_path, 'rt') as f:
        for line in f:
            if not line.startswith('>'):
                total_length += len(line.strip())
    return total_length

def infer_genome_id_from_fasta(filename):
    """Extract genome ID from FASTA filename"""
    name = filename.stem  # removes .gz
    if name.endswith('.fna'):
        name = name[:-4]  # remove .fna
    if name.endswith('_genomic'):
        name = name[:-8]  # remove _genomic
    return name

print("Loading effector data...")
df_sim = pd.read_csv(SIMILARITY_FILE, sep='\t', index_col=0)
df_cov = pd.read_csv(COVERAGE_FILE, sep='\t', index_col=0)
df_eval = pd.read_csv(EVALUE_FILE, sep='\t', index_col=0)
print(f"Loaded data for {len(df_sim)} genomes and {len(df_sim.columns)} effectors")

# Apply thresholds to create binary presence/absence matrix
print(f"Applying thresholds: similarity≥{DEFAULT_MIN_SIMILARITY}%, coverage≥{DEFAULT_MIN_COVERAGE}%, e-value≤{DEFAULT_MAX_EVALUE}")
presence = (
    (df_sim >= DEFAULT_MIN_SIMILARITY) & 
    (df_cov >= DEFAULT_MIN_COVERAGE) & 
    (df_eval <= DEFAULT_MAX_EVALUE)
).fillna(False).astype(int)

# Count effectors per genome
effectors_per_genome = presence.sum(axis=1)

# Get genome lengths
print("Calculating genome lengths...")
fasta_dir = Path(FASTA_DIR)
genome_lengths = {}

fasta_files = list(fasta_dir.glob("*.fna.gz"))
for fasta_path in tqdm(fasta_files, desc="Processing genomes"):
    genome_id = infer_genome_id_from_fasta(fasta_path)
    genome_lengths[genome_id] = get_genome_length(fasta_path)

print(f"Found lengths for {len(genome_lengths)} genomes")

# Match genome IDs and prepare data for plotting
x_lengths = []
y_effectors = []

for genome_id in effectors_per_genome.index:
    if genome_id in genome_lengths:
        x_lengths.append(genome_lengths[genome_id])
        y_effectors.append(effectors_per_genome[genome_id])
    else:
        # Try partial matching
        matched = False
        for genome_key in genome_lengths.keys():
            if genome_id in genome_key or genome_key in genome_id:
                x_lengths.append(genome_lengths[genome_key])
                y_effectors.append(effectors_per_genome[genome_id])
                matched = True
                break
        if not matched:
            print(f"Warning: No genome length found for {genome_id}")

print(f"\nMatched {len(x_lengths)} genomes with both length and effector data")

fig, ax = plt.subplots(figsize=(4, 3))
ax.scatter(x_lengths, y_effectors, s=50, color='salmon', edgecolors='black', linewidths=1, alpha=1)
ax.set_xlabel('Genome Length (bp)', fontsize=10)
ax.set_ylabel('Number of Effectors', fontsize=10)
ax.set_xscale('log')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()

print(f"Saving figure to {OUTPUT_FILE}")
# plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_FILE.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')

print("Done!")
print(f"Genome length range: {min(x_lengths):,} - {max(x_lengths):,} bp")
print(f"Effector count range: {min(y_effectors)} - {max(y_effectors)}")