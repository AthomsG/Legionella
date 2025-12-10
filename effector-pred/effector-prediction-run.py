import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

embeddings_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings/embeddings_esm2.npy'
labels_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings/umap_coordinates_esm2.tsv'
output_dir = '/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/effector-pred'

NON_EFFECTOR_RATIO = 1
N_ECOLI_GENES = 500

os.makedirs(output_dir, exist_ok=True)

print("Loading data...")
embeddings = np.load(embeddings_path)
df = pd.read_csv(labels_path, sep='\t')

print(f"Embeddings shape: {embeddings.shape}")
print(f"Labels shape: {df.shape}")

effector_mask = df['label'] == 'effector'
n_effectors = effector_mask.sum()
print(f"\nEffectors: {n_effectors}")
print(f"Non-effectors: {(~effector_mask).sum()}")

effector_indices = df[effector_mask].index.tolist()
non_effector_indices = df[~effector_mask].index.tolist()

np.random.seed(42)
sampled_non_effector_indices = np.random.choice(non_effector_indices, size=n_effectors * NON_EFFECTOR_RATIO, replace=False)

balanced_indices = effector_indices + sampled_non_effector_indices.tolist()
balanced_labels = [1] * n_effectors + [0] * (n_effectors * NON_EFFECTOR_RATIO)

X = embeddings[balanced_indices]
y = np.array(balanced_labels)

print(f"\nBalanced dataset: {len(balanced_indices)} samples ({n_effectors} effectors, {n_effectors * NON_EFFECTOR_RATIO} non-effectors)")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

class ProteinDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = torch.FloatTensor(embeddings)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]

class EffectorClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )
    
    def forward(self, x):
        return self.network(x)

train_dataset = ProteinDataset(X_train, y_train)
test_dataset = ProteinDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

model = EffectorClassifier(input_dim=X.shape[1]).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("\nTraining model...")
n_epochs = 25
train_losses = []
test_losses = []

for epoch in tqdm(range(n_epochs), desc="Training epochs"):
    model.train()
    train_loss = 0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            test_loss += loss.item()
    
    train_losses.append(train_loss / len(train_loader))
    test_losses.append(test_loss / len(test_loader))
    
    if (epoch + 1) % 10 == 0:
        tqdm.write(f"Epoch {epoch+1}/{n_epochs} - Train Loss: {train_losses[-1]:.4f}, Test Loss: {test_losses[-1]:.4f}")

print("\nEvaluating model...")
model.eval()
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=['Non-effector', 'Effector']))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

cm = confusion_matrix(all_labels, all_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
            xticklabels=['Non-effector', 'Effector'],
            yticklabels=['Non-effector', 'Effector'])
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('True')
axes[0].set_title('Confusion Matrix')

fpr, tpr, _ = roc_curve(all_labels, all_probs)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve')
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/evaluation_metrics.png', dpi=300, bbox_inches='tight')
print(f"\nEvaluation plots saved to {output_dir}/evaluation_metrics.png")

print("\nPredicting on all unused non-effectors...")
unused_non_effector_indices = [idx for idx in non_effector_indices if idx not in sampled_non_effector_indices]
X_unused = embeddings[unused_non_effector_indices]

unused_dataset = torch.FloatTensor(X_unused)
unused_loader = DataLoader(unused_dataset, batch_size=32, shuffle=False)

unused_probs = []
with torch.no_grad():
    for batch_X in unused_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        probs = torch.softmax(outputs, dim=1)
        unused_probs.extend(probs[:, 1].cpu().numpy())

unused_probs = np.array(unused_probs)
unused_preds = (unused_probs > 0.5).astype(int)

results_df = pd.DataFrame({
    'id': df.iloc[unused_non_effector_indices]['id'].values,
    'effector_probability': unused_probs,
    'predicted_class': ['effector' if p == 1 else 'non-effector' for p in unused_preds]
})

results_df.to_csv(f'{output_dir}/unused_non_effector_predictions.tsv', sep='\t', index=False)
print(f"Predictions saved to {output_dir}/unused_non_effector_predictions.tsv")

print(f"\nPredictions on unused non-effectors:")
print(f"  Total: {len(unused_probs)}")
print(f"  Predicted as effector: {unused_preds.sum()} ({100*unused_preds.sum()/len(unused_preds):.2f}%)")
print(f"  Mean effector probability: {unused_probs.mean():.4f}")

print("\n" + "="*60)
print("EVALUATING ON NEW EFFECTORS")
print("="*60)

new_effector_embeddings_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings/new_effectors_embeddings_esm2.npy'
new_effector_metadata_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings/new_effectors_metadata.tsv'

print("\nLoading new effector embeddings...")
new_effector_embeddings = np.load(new_effector_embeddings_path)
new_effector_df = pd.read_csv(new_effector_metadata_path, sep='\t')

print(f"Found {len(new_effector_embeddings)} new effectors")

print("Predicting on new effectors...")
new_effector_dataset = torch.FloatTensor(new_effector_embeddings)
new_effector_loader = DataLoader(new_effector_dataset, batch_size=32, shuffle=False)

new_effector_probs = []
with torch.no_grad():
    for batch_X in new_effector_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        probs = torch.softmax(outputs, dim=1)
        new_effector_probs.extend(probs[:, 1].cpu().numpy())

new_effector_probs = np.array(new_effector_probs)
new_effector_preds = (new_effector_probs > 0.5).astype(int)

new_effector_results_df = pd.DataFrame({
    'id': new_effector_df['id'].values,
    'effector_probability': new_effector_probs,
    'predicted_class': ['effector' if p == 1 else 'non-effector' for p in new_effector_preds]
})

new_effector_results_df.to_csv(f'{output_dir}/new_effector_predictions.tsv', sep='\t', index=False)
print(f"\nNew effector predictions saved to {output_dir}/new_effector_predictions.tsv")

print(f"\nPredictions on new effectors:")
print(f"  Total: {len(new_effector_probs)}")
print(f"  Predicted as effector: {new_effector_preds.sum()} ({100*new_effector_preds.sum()/len(new_effector_preds):.2f}%)")
print(f"  Mean effector probability: {new_effector_probs.mean():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(new_effector_probs, bins=30, edgecolor='black', alpha=0.7, color='red')
axes[0].axvline(0.5, color='black', linestyle='--', label='Decision threshold')
axes[0].set_xlabel('Effector probability')
axes[0].set_ylabel('Count')
axes[0].set_title(f'New effectors (n={len(new_effector_probs)})')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].hist(unused_probs, bins=30, edgecolor='black', alpha=0.7, color='blue')
axes[1].axvline(0.5, color='black', linestyle='--', label='Decision threshold')
axes[1].set_xlabel('Effector probability')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Unused ORFs (n={len(unused_probs)})')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/prediction_distributions.png', dpi=300, bbox_inches='tight')
print(f"\nDistribution plots saved to {output_dir}/prediction_distributions.png")

print("\nGenerating UMAP visualization of training/test split...")
train_indices = balanced_indices[:len(X_train)]
test_indices = balanced_indices[len(X_train):]

train_mask = np.zeros(len(df), dtype=bool)
test_mask = np.zeros(len(df), dtype=bool)
train_mask[train_indices] = True
test_mask[test_indices] = True

all_other_mask = ~(train_mask | test_mask | effector_mask)

plt.figure(figsize=(10, 8))

plt.scatter(df.loc[all_other_mask, 'umap1'], df.loc[all_other_mask, 'umap2'],
            c='gray', alpha=0.1, s=5, label=f'Unused ORFs (n={all_other_mask.sum()})', zorder=1)

plt.scatter(df.loc[train_mask & ~effector_mask, 'umap1'], df.loc[train_mask & ~effector_mask, 'umap2'],
            c='C0', alpha=0.6, s=25, label=f'Training ORFs (n={(train_mask & ~effector_mask).sum()})', zorder=2)

plt.scatter(df.loc[test_mask & ~effector_mask, 'umap1'], df.loc[test_mask & ~effector_mask, 'umap2'],
            c='C0', alpha=0.6, s=25, marker='x', label=f'Test ORFs (n={(test_mask & ~effector_mask).sum()})', zorder=3)

plt.scatter(df.loc[train_mask & effector_mask, 'umap1'], df.loc[train_mask & effector_mask, 'umap2'],
            c='C1', alpha=0.6, s=25, label=f'Training Effectors (n={(train_mask & effector_mask).sum()})', zorder=4)

plt.scatter(df.loc[test_mask & effector_mask, 'umap1'], df.loc[test_mask & effector_mask, 'umap2'],
            c='C1', alpha=0.6, s=25, marker='x', label=f'Test Effectors (n={(test_mask & effector_mask).sum()})', zorder=5)

plt.xlabel('UMAP 1', fontsize=12)
plt.ylabel('UMAP 2', fontsize=12)
plt.title('Training/Test Split in UMAP Space', fontsize=14)
plt.legend(fontsize=9, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(f'{output_dir}/umap_train_test_split.png', dpi=300, bbox_inches='tight')
print(f"UMAP visualization saved to {output_dir}/umap_train_test_split.png")

################################################################################
# E. COLI NEGATIVE CONTROL EVALUATION
################################################################################

from Bio import SeqIO
from transformers import AutoTokenizer, EsmModel
import random

print("\n" + "="*60)
print("EVALUATING ON E. COLI (NEGATIVE CONTROL)")
print("="*60)

ecoli_fasta_path = '/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/exploratory-scripts/ecoli_proteins.faa'
esm2_model_name = "facebook/esm2_t30_150M_UR50D"

print("\nLoading ESM2 model for E. coli embeddings...")
esm2_tokenizer = AutoTokenizer.from_pretrained(esm2_model_name)
esm2_model = EsmModel.from_pretrained(esm2_model_name).to(device)
esm2_model.eval()

ecoli_seqs_all = []
ecoli_ids_all = []

print("Loading E. coli proteins...")
for record in SeqIO.parse(ecoli_fasta_path, 'fasta'):
    ecoli_seqs_all.append(str(record.seq))
    ecoli_ids_all.append(record.id)

print(f"Found {len(ecoli_seqs_all)} total E. coli proteins")
print(f"Randomly sampling {N_ECOLI_GENES} proteins...")

random.seed(42)
sample_indices = random.sample(range(len(ecoli_seqs_all)), min(N_ECOLI_GENES, len(ecoli_seqs_all)))
ecoli_seqs = [ecoli_seqs_all[i] for i in sample_indices]
ecoli_ids = [ecoli_ids_all[i] for i in sample_indices]

print(f"Sampled {len(ecoli_seqs)} E. coli proteins")

print("Generating embeddings for E. coli proteins...")
ecoli_embeddings = []
batch_size = 8

for i in tqdm(range(0, len(ecoli_seqs), batch_size), desc="Embedding E. coli proteins"):
    batch_seqs = ecoli_seqs[i:i+batch_size]
    
    inputs = esm2_tokenizer(batch_seqs, return_tensors="pt", truncation=True, max_length=1024, padding=True).to(device)
    with torch.no_grad():
        outputs = esm2_model(**inputs)
        batch_emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        ecoli_embeddings.extend(batch_emb)

ecoli_embeddings = np.array(ecoli_embeddings)

print("Predicting on E. coli proteins...")
ecoli_dataset = torch.FloatTensor(ecoli_embeddings)
ecoli_loader = DataLoader(ecoli_dataset, batch_size=32, shuffle=False)

ecoli_probs = []
with torch.no_grad():
    for batch_X in ecoli_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        probs = torch.softmax(outputs, dim=1)
        ecoli_probs.extend(probs[:, 1].cpu().numpy())

ecoli_probs = np.array(ecoli_probs)
ecoli_preds = (ecoli_probs > 0.5).astype(int)

ecoli_results_df = pd.DataFrame({
    'id': ecoli_ids,
    'effector_probability': ecoli_probs,
    'predicted_class': ['effector' if p == 1 else 'non-effector' for p in ecoli_preds]
})

ecoli_results_df.to_csv(f'{output_dir}/ecoli_predictions.tsv', sep='\t', index=False)
print(f"\nE. coli predictions saved to {output_dir}/ecoli_predictions.tsv")

print(f"\nPredictions on E. coli proteins (should be mostly non-effectors):")
print(f"  Total: {len(ecoli_probs)}")
print(f"  Predicted as effector: {ecoli_preds.sum()} ({100*ecoli_preds.sum()/len(ecoli_preds):.2f}%)")
print(f"  Mean effector probability: {ecoli_probs.mean():.4f}")

fig, axes = plt.subplots(1, 3, figsize=(12, 3))

axes[0].hist(new_effector_probs, bins=30, edgecolor='black', alpha=0.7, color='red')
axes[0].axvline(0.5, color='black', linestyle='--', label='Decision threshold')
axes[0].set_xlabel('Effector probability')
axes[0].set_ylabel('Count')
axes[0].set_yscale('log')
axes[0].set_title(f'New effectors (n={len(new_effector_probs)})')
# axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].hist(unused_probs, bins=30, edgecolor='black', alpha=0.7, color='blue')
axes[1].axvline(0.5, color='black', linestyle='--', label='Decision threshold')
axes[1].set_xlabel('Effector probability')
axes[1].set_ylabel('Count')
axes[1].set_yscale('log')
axes[1].set_title(f'Unused Legionella ORFs (n={len(unused_probs)})')
# axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].hist(ecoli_probs, bins=30, edgecolor='black', alpha=0.7, color='brown')
axes[2].axvline(0.5, color='black', linestyle='--', label='Decision threshold')
axes[2].set_xlabel('Effector probability')
axes[2].set_ylabel('Count')
axes[2].set_yscale('log')
axes[2].set_title(f'E. coli proteins (n={len(ecoli_probs)})')
# axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/all_prediction_distributions.png', dpi=300, bbox_inches='tight')
print(f"\nAll distribution plots saved to {output_dir}/all_prediction_distributions.png")

################################################################################
# UMAP VISUALIZATION: ALL EFFECTORS VS E. COLI
################################################################################

import umap

print("\n" + "="*60)
print("GENERATING UMAP: ALL EFFECTORS VS E. COLI")
print("="*60)

print("\nCombining all effector embeddings...")
# Original effectors from training/test
original_effector_embeddings = embeddings[effector_indices]

# New effectors
combined_effector_embeddings = np.vstack([original_effector_embeddings, new_effector_embeddings])

print(f"  Original effectors: {len(original_effector_embeddings)}")
print(f"  New effectors: {len(new_effector_embeddings)}")
print(f"  Total effectors: {len(combined_effector_embeddings)}")
print(f"  E. coli proteins: {len(ecoli_embeddings)}")

# Combine all embeddings for UMAP
all_embeddings_for_umap = np.vstack([combined_effector_embeddings, ecoli_embeddings])
labels_for_umap = ['effector'] * len(combined_effector_embeddings) + ['ecoli'] * len(ecoli_embeddings)

print("\nRunning UMAP dimensionality reduction...")
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
umap_coords = reducer.fit_transform(all_embeddings_for_umap)

effector_coords = umap_coords[:len(combined_effector_embeddings)]
ecoli_coords = umap_coords[len(combined_effector_embeddings):]

plt.figure(figsize=(6, 4))

plt.scatter(ecoli_coords[:, 0], ecoli_coords[:, 1],
            c='green', alpha=0.6, s=30, label=f'E. coli proteins (n={len(ecoli_coords)})', zorder=1)

plt.scatter(effector_coords[:, 0], effector_coords[:, 1],
            c='red', alpha=0.7, s=40, label=f'All effectors (n={len(effector_coords)})', zorder=2)

plt.xlabel('UMAP 1', fontsize=12)
plt.ylabel('UMAP 2', fontsize=12)
plt.title('UMAP: All Effectors vs E. coli Proteins', fontsize=14)
plt.legend(fontsize=10, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(f'{output_dir}/umap_effectors_vs_ecoli.png', dpi=300, bbox_inches='tight')
print(f"\nUMAP visualization saved to {output_dir}/umap_effectors_vs_ecoli.png")