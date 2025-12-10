import pandas as pd
import matplotlib.pyplot as plt
import os

coords_file = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings/umap_coordinates_esm2.tsv'
plot_dir = 'plots'

os.makedirs(plot_dir, exist_ok=True)

df = pd.read_csv(coords_file, sep='\t')

non_effectors = df[df['label'] == 'non-effector']
effectors = df[df['label'] == 'effector']

plt.figure(figsize=(6, 4))

plt.hexbin(non_effectors['umap1'], non_effectors['umap2'], 
           gridsize=50, cmap='viridis', mincnt=1, alpha=0.8, bins='log')
plt.colorbar(label='Non-effector density (log scale)')

plt.scatter(effectors['umap1'], effectors['umap2'], 
            c='red', marker='o', s=10, linewidths=2, 
            label=f'Effectors (n={len(effectors)})', zorder=5, alpha=0.5)

plt.xlabel('UMAP 1', fontsize=12)
plt.ylabel('UMAP 2', fontsize=12)
plt.title('ESM2 Embeddings: Effectors vs Non-effectors', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()

output_path = f'{plot_dir}/umap_effectors_hexbin.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to {output_path}")

print(f"\nSummary:")
print(f"  Non-effectors: {len(non_effectors)}")
print(f"  Effectors: {len(effectors)}")
