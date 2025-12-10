# Run with python 3.13: module load Python/3.13.5-GCCcore-14.3.0

import pandas as pd
import numpy as np
from Bio import SeqIO
import torch
from transformers import AutoTokenizer, EsmModel
import umap
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

mmseqs_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/mmseqs2/representative_sequences.fasta'
effector_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/effectors/effectors_from_papers.faa'
out_dir = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings'

os.makedirs(out_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

BATCH_SIZE = 64
MODEL = "facebook/esm2_t30_150M_UR50D"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = EsmModel.from_pretrained(MODEL).to(device)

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
for i in tqdm(range(0, len(sequences), BATCH_SIZE), desc="Processing batches"):
    batch_seqs = sequences[i:i+BATCH_SIZE]
    
    inputs = tokenizer(batch_seqs, return_tensors="pt", truncation=True, max_length=1024, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        batch_emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        embeddings.extend(batch_emb)

embeddings = np.array(embeddings)

np.save(f'{out_dir}/embeddings_esm2.npy', embeddings)
print(f"Embeddings saved to {out_dir}/embeddings_esm2.npy")

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
embedding_2d = reducer.fit_transform(embeddings)

df = pd.DataFrame({
    'id': ids,
    'label': labels,
    'umap1': embedding_2d[:, 0],
    'umap2': embedding_2d[:, 1]
})

df.to_csv(f'{out_dir}/umap_coordinates_esm2.tsv', sep='\t', index=False)
print(f"Coordinates saved to {out_dir}/umap_coordinates_esm2.tsv")