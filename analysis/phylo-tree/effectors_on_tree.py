import pandas as pd
import matplotlib.pyplot as plt
from Bio import Phylo
import numpy as np
import sys
from src.tree_sorting import sort_effectors_by_tree

# File paths
TREE_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/tree/phylogeny/legionella_bac120.treefile"
SIMILARITY_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/effector_metrics.similarity.tsv"
COVERAGE_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/effector_metrics.coverage.tsv"
EVALUE_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/effector_metrics.evalue.tsv"
OUTPUT_FILE = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/analysis/phylo-tree/plots/effectors_on_tree.png" 

# Thresholds
DEFAULT_MIN_SIMILARITY = 90.0
DEFAULT_MIN_COVERAGE = 80.0
DEFAULT_MAX_EVALUE = 1e-30

# Load the phylogenetic tree
print("Loading tree...")
tree = Phylo.read(TREE_FILE, "newick")

# Apply midpoint rooting
print("Applying midpoint rooting...")
tree.root_at_midpoint()

# Get the order of taxa in the tree (after rooting, ladderize for visual clarity)
tree.ladderize()

def get_tree_leaf_order(tree):
    """Extract leaf names in the order they appear in the tree (from tips)"""
    leaves = []
    for clade in tree.get_terminals():
        leaves.append(clade.name)
    return leaves

leaf_order = get_tree_leaf_order(tree)
print(f"Found {len(leaf_order)} taxa in tree")

# Load the effector data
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

# Match genome IDs between tree and dataframe
print("\nMatching genomes between tree and data matrix...")

# Handle .genes suffix mismatch
if not leaf_order[0].endswith('.genes') and presence.index[0].endswith('.genes'):
    presence.index = [idx.replace('.genes', '') for idx in presence.index]

common_genomes = [leaf for leaf in leaf_order if leaf in presence.index]
print(f"Matched {len(common_genomes)} genomes")

# Reorder dataframe to match tree order
df_ordered = presence.loc[common_genomes]

# Sort effectors using custom phylogenetic-based sorting
print("\nSorting effectors by phylogenetic distribution...")
effector_order_names = sort_effectors_by_tree(tree, df_ordered, verbose=True)

# Reorder columns by custom sorting
df_ordered = df_ordered[effector_order_names]
print(f"Reordered {len(effector_order_names)} effectors")

# Calculate figure size to make matrix entries square
n_genomes = len(df_ordered)
n_effectors = len(df_ordered.columns)
square_size = 0.15  # inches per matrix cell
heatmap_width = n_effectors * square_size
heatmap_height = n_genomes * square_size
tree_width = 8  # increased width for tree

fig_width = tree_width + heatmap_width + 1  # +1 for margin
fig_height = max(8, heatmap_height)

print(f"Creating figure: {fig_width:.1f} x {fig_height:.1f} inches")

fig = plt.figure(figsize=(fig_width, fig_height))
gs = fig.add_gridspec(1, 2, width_ratios=[tree_width, heatmap_width], wspace=0.02)

# Plot tree (left)
ax_tree = fig.add_subplot(gs[0])
Phylo.draw(tree, axes=ax_tree, do_show=False, show_confidence=False, label_func=lambda x: None)
ax_tree.set_ylabel("")
ax_tree.set_xlabel("Evolutionary Distance", fontsize=10)
ax_tree.spines['top'].set_visible(False)
ax_tree.spines['right'].set_visible(False)
ax_tree.set_title("Phylogenetic Tree (Midpoint Rooted)", fontsize=12, pad=10)

# Plot headmap (right)
ax_heatmap = fig.add_subplot(gs[1])

im = ax_heatmap.imshow(df_ordered.values, aspect='auto', cmap='Reds', 
                       vmin=0, vmax=1, interpolation='nearest', origin='lower')

# Grid lines to see individual squares
ax_heatmap.set_xticks(np.arange(n_effectors) - 0.5, minor=True)
ax_heatmap.set_yticks(np.arange(n_genomes) - 0.5, minor=True)
ax_heatmap.grid(which='minor', color='lightgray', linestyle='-', linewidth=0.5)
ax_heatmap.tick_params(which='minor', size=0)

# Remove tick labels
ax_heatmap.set_xticks([])
ax_heatmap.set_yticks([])
ax_heatmap.set_xlabel(f"Effectors (n={n_effectors})", fontsize=10)
ax_heatmap.set_ylabel(f"Genomes (n={n_genomes})", fontsize=10)
ax_heatmap.set_title("Effector Presence/Absence (Phylo-sorted)", fontsize=12, pad=10)

print(f"Saving figure to {OUTPUT_FILE}")
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight')
print("Done!")