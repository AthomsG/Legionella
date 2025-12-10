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
from collections import defaultdict

embeddings_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings/embeddings_esm2.npy'
labels_path = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/embeddings/umap_coordinates_esm2.tsv'
output_dir = '/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/effector-pred'

NON_EFFECTOR_RATIO = 1
N_RUNS = 50
N_EPOCHS = 15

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

all_aucs = []
all_predictions = defaultdict(lambda: {'test_count': 0, 'effector_count': 0, 'probs': []})

for run in range(N_RUNS):
    print(f"\n{'='*60}")
    print(f"RUN {run+1}/{N_RUNS}")
    print(f"{'='*60}")
    
    run_dir = os.path.join(output_dir, f'run_{run+1:03d}')
    os.makedirs(run_dir, exist_ok=True)
    
    np.random.seed(42 + run)
    sampled_non_effector_indices = np.random.choice(non_effector_indices, size=n_effectors * NON_EFFECTOR_RATIO, replace=False)
    
    balanced_indices = effector_indices + sampled_non_effector_indices.tolist()
    balanced_labels = [1] * n_effectors + [0] * (n_effectors * NON_EFFECTOR_RATIO)
    
    X = embeddings[balanced_indices]
    y = np.array(balanced_labels)
    
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, balanced_indices, test_size=0.2, random_state=42 + run, stratify=y
    )
    
    train_dataset = ProteinDataset(X_train, y_train)
    test_dataset = ProteinDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = EffectorClassifier(input_dim=X.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in tqdm(range(N_EPOCHS), desc=f"Run {run+1} - Training"):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            model.eval()
            test_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    test_loss += loss.item()
            tqdm.write(f"  Epoch {epoch+1}/{N_EPOCHS} - Test Loss: {test_loss/len(test_loader):.4f}")
    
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
    
    with open(f'{run_dir}/metrics.txt', 'w') as f:
        f.write(f"Run {run+1} Classification Metrics\n")
        f.write("="*50 + "\n\n")
        f.write(classification_report(all_labels, all_preds, target_names=['Non-effector', 'Effector']))
    
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    run_auc = auc(fpr, tpr)
    all_aucs.append(run_auc)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
                xticklabels=['Non-effector', 'Effector'],
                yticklabels=['Non-effector', 'Effector'])
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    axes[0].set_title(f'Confusion Matrix - Run {run+1}')
    
    axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {run_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title(f'ROC Curve - Run {run+1}')
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{run_dir}/evaluation_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    train_mask = np.zeros(len(df), dtype=bool)
    test_mask = np.zeros(len(df), dtype=bool)
    train_mask[idx_train] = True
    test_mask[idx_test] = True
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
    plt.title(f'Training/Test Split - Run {run+1}', fontsize=14)
    plt.legend(fontsize=9, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{run_dir}/umap_train_test_split.png', dpi=300, bbox_inches='tight')
    plt.close()
    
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
    
    for idx, prob in zip(unused_non_effector_indices, unused_probs):
        orf_id = df.iloc[idx]['id']
        all_predictions[orf_id]['test_count'] += 1
        all_predictions[orf_id]['probs'].append(prob)
        if prob > 0.5:
            all_predictions[orf_id]['effector_count'] += 1

print(f"\n{'='*60}")
print("MACRO ANALYSIS")
print(f"{'='*60}")

macro_dir = os.path.join(output_dir, 'macro_analysis')
os.makedirs(macro_dir, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(all_aucs, bins=10, edgecolor='black', alpha=0.7)
axes[0].axvline(np.mean(all_aucs), color='red', linestyle='--', label=f'Mean: {np.mean(all_aucs):.3f}')
axes[0].set_xlabel('AUC')
axes[0].set_ylabel('Frequency')
axes[0].set_title(f'Distribution of AUC across {N_RUNS} runs')
axes[0].legend()
axes[0].grid(alpha=0.3)

prediction_summary = []
for orf_id, stats in all_predictions.items():
    if stats['test_count'] > 0:
        effector_rate = stats['effector_count'] / stats['test_count']
        mean_prob = np.mean(stats['probs'])
        prediction_summary.append({
            'id': orf_id,
            'test_count': stats['test_count'],
            'effector_count': stats['effector_count'],
            'effector_rate': effector_rate,
            'mean_probability': mean_prob
        })

summary_df = pd.DataFrame(prediction_summary)
summary_df = summary_df.sort_values('effector_rate', ascending=False)

axes[1].hist(summary_df['effector_rate'], bins=30, edgecolor='black', alpha=0.7)
axes[1].set_xlabel('Effector prediction rate')
axes[1].set_ylabel('Number of ORFs')
axes[1].set_title(f'Distribution of effector prediction rates\nacross unused ORFs')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{macro_dir}/macro_metrics.png', dpi=300, bbox_inches='tight')
plt.close()

summary_df.to_csv(f'{macro_dir}/orf_prediction_summary.tsv', sep='\t', index=False)

print(f"\nAUC Statistics:")
print(f"  Mean: {np.mean(all_aucs):.4f}")
print(f"  Std: {np.std(all_aucs):.4f}")
print(f"  Min: {np.min(all_aucs):.4f}")
print(f"  Max: {np.max(all_aucs):.4f}")

print(f"\nORF Prediction Summary:")
print(f"  Total ORFs tested: {len(summary_df)}")
print(f"  ORFs predicted as effector >50% of time: {(summary_df['effector_rate'] > 0.5).sum()}")
print(f"  ORFs predicted as effector >80% of time: {(summary_df['effector_rate'] > 0.8).sum()}")
print(f"\nTop 10 ORFs most frequently predicted as effectors:")
print(summary_df.head(10).to_string(index=False))

print(f"\nAll results saved in {output_dir}")
print(f"  - Per-run results: {output_dir}/run_XXX/")
print(f"  - Macro analysis: {macro_dir}/")