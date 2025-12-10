# Run with python 3.13: module load Python/3.13.5-GCCcore-14.3.0

import pandas as pd
import numpy as np
from Bio import SeqIO
import torch
from huggingface_hub import login
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, SamplingConfig
from esm.utils.constants.models import ESM3_OPEN_SMALL
import umap
import matplotlib.pyplot as plt

# login() # uncomment if model not cached. You have to create an access token!

mmseqs_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/mmseqs2/representative_sequences.fasta'
effector_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/effectors/effectors_from_papers.faa'
out_dir = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ESM3.from_pretrained(ESM3_OPEN_SMALL, device=device)

sequences = []
labels = []
ids = []

for record in SeqIO.parse(mmseqs_path, 'fasta'):
    sequences.append(str(record.seq))
    labels.append('non-effector')
    ids.append(record.id)

for record in SeqIO.parse(effector_path, 'fasta'):
    sequences.append(str(record.seq))
    labels.append('effector')
    ids.append(record.id)

print(f"Total sequences: {len(sequences)}")
print(f"Effectors: {sum(1 for l in labels if l == 'effector')}")
print(f"Non-effectors: {sum(1 for l in labels if l == 'non-effector')}")

embeddings = []
for i, seq in enumerate(sequences):
    if i % 100 == 0:
        print(f"Processing {i}/{len(sequences)}")
    
    protein = ESMProtein(sequence=seq)
    protein_tensor = model.encode(protein)
    with torch.no_grad():
        output = model.forward_and_sample(
            protein_tensor, SamplingConfig(return_per_residue_embeddings=True)
        )
        emb = output.per_residue_embedding.mean(dim=0).cpu().numpy()
        embeddings.append(emb)

embeddings = np.array(embeddings)

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
embedding_2d = reducer.fit_transform(embeddings)

plt.figure(figsize=(6, 4))
colors = ['C0' if l == 'non-effector' else 'C1' for l in labels]
plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=colors, alpha=0.6, s=10)
plt.xlabel('UMAP 1')
plt.ylabel('UMAP 2')
plt.title('ESM3 embeddings: Effectors vs Non-effectors')
plt.legend(['Non-effector', 'Effector'])
plt.savefig(f'{out_dir}/umap_effectors.png', dpi=300, bbox_inches='tight')
print(f"Plot saved to {out_dir}/umap_effectors.png")

df = pd.DataFrame({
    'id': ids,
    'label': labels,
    'umap1': embedding_2d[:, 0],
    'umap2': embedding_2d[:, 1]
})
df.to_csv(f'{out_dir}/umap_coordinates.tsv', sep='\t', index=False)
print(f"Coordinates saved to {out_dir}/umap_coordinates.tsv")