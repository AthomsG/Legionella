import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

cluster_file = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/mmseqs2/clusters.tsv.gz'
plot_dir = 'plots'

os.makedirs(plot_dir, exist_ok=True)

df = pd.read_csv(cluster_file, sep='\t', header=None, names=['representative', 'member'])

total_sequences = len(df)
num_clusters = df['representative'].nunique()
reduction = (1 - num_clusters / total_sequences) * 100

print(f"Total sequences: {total_sequences:,}")
print(f"Number of clusters: {num_clusters:,}")
print(f"Reduction: {reduction:.1f}%")

cluster_sizes = df.groupby('representative').size()

plt.figure(figsize=(4, 3))
bins = np.logspace(0, np.log10(cluster_sizes.max()), 50)
plt.hist(cluster_sizes, bins=bins, edgecolor='white', zorder=10)
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Cluster size (sequences per cluster)')
plt.ylabel('Number of clusters')
plt.grid(True, alpha=0.3, zorder=-1)
plt.tight_layout()
plt.savefig(f'{plot_dir}/cluster_size_distribution.png', dpi=300)
print(f"Plot saved to {plot_dir}/cluster_size_distribution.png")