import numpy as np
import pandas as pd
from Bio import SeqIO
import torch
from transformers import AutoTokenizer, EsmModel
from tqdm import tqdm
import os

new_effector_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/effectors/MORE_effectors_from_papers.faa'
out_dir = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings'

os.makedirs(out_dir, exist_ok=True)

BATCH_SIZE = 32
MODEL = "facebook/esm2_t30_150M_UR50D"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

print("Loading ESM2 model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = EsmModel.from_pretrained(MODEL).to(device)
model.eval()

sequences = []
ids = []

print("Loading new effectors...")
for record in SeqIO.parse(new_effector_path, 'fasta'):
    sequences.append(str(record.seq))
    ids.append(record.id)

print(f"Found {len(sequences)} new effectors")

print("Generating embeddings...")
embeddings = []
for i in tqdm(range(0, len(sequences), BATCH_SIZE), desc="Processing batches"):
    batch_seqs = sequences[i:i+BATCH_SIZE]
    
    inputs = tokenizer(batch_seqs, return_tensors="pt", truncation=True, max_length=1024, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        batch_emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        embeddings.extend(batch_emb)

embeddings = np.array(embeddings)

np.save(f'{out_dir}/new_effectors_embeddings_esm2.npy', embeddings)
print(f"Embeddings saved to {out_dir}/new_effectors_embeddings_esm2.npy")

df = pd.DataFrame({
    'id': ids,
    'label': ['new_effector'] * len(ids)
})

df.to_csv(f'{out_dir}/new_effectors_metadata.tsv', sep='\t', index=False)
print(f"Metadata saved to {out_dir}/new_effectors_metadata.tsv")

print(f"\nSummary:")
print(f"  Total new effectors: {len(sequences)}")
print(f"  Embedding shape: {embeddings.shape}")