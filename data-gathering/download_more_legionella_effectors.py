import pandas as pd
import requests
import os
from tqdm import tqdm

URL = "https://proteins.pathogens3d.org/data/data.legionella-effectors.tsv"

base_outdir = "/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes"
effector_dir = os.path.join(base_outdir, "effectors")
os.makedirs(effector_dir, exist_ok=True)

combined_fasta_path = os.path.join(effector_dir, "MORE_effectors_from_papers.faa")
failed_path = os.path.join(effector_dir, "MORE_effectors_failed.tsv")

print("Downloading effector data...")
df = pd.read_csv(URL, sep="\t")
print(f"Found {len(df)} effectors")

def fetch_fasta_by_accession(uniprot_id: str):
    if pd.isna(uniprot_id) or not uniprot_id:
        return None
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
    except Exception:
        return None

    text = r.text.strip()
    if not text.startswith(">"):
        return None
    return text + "\n"

failed = []

with open(combined_fasta_path, "w") as out_faa:
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Fetching sequences"):
        uniprot_id = row["Uniprot"]
        gene_name = row.get("Gene name", "unknown")
        locus_name = row.get("Locus name", "unknown")

        fasta = fetch_fasta_by_accession(uniprot_id)
        if fasta is None:
            failed.append(
                {
                    "Uniprot": uniprot_id,
                    "Gene name": gene_name,
                    "Locus name": locus_name,
                }
            )
            continue

        out_faa.write(fasta)

print(f"\nDownloaded {len(df) - len(failed)} effectors to {combined_fasta_path}")

if failed:
    failed_df = pd.DataFrame(failed)
    failed_df.to_csv(failed_path, sep="\t", index=False)
    print(f"{len(failed)} FAILED → see: {failed_path}")
else:
    print("All effectors downloaded successfully!")