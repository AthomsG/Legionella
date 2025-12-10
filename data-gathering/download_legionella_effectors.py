#!/usr/bin/env python

import os
import requests

effector_list_path = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/data-gathering/effector-list-from-papers.txt"

base_outdir = "/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes"
effector_dir = os.path.join(base_outdir, "effectors")
os.makedirs(effector_dir, exist_ok=True)

combined_fasta_path = os.path.join(effector_dir, "effectors_from_papers.faa")
failed_path = os.path.join(effector_dir, "effectors_failed.tsv")

# UniProt FASTA stream endpoint
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/stream"


def parse_effector_file(path):
    """Extract locus_tag and gene_name from the file."""
    effectors = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("Burstein"):
                continue

            parts = line.split()

            # 2009 format: lpgXXXX name
            if parts[0].startswith("lpg"):
                locus, name = parts[0], parts[1]

            # 2016 format: name ... lpgXXXX
            elif parts[-1].startswith("lpg"):
                locus, name = parts[-1], parts[0]

            else:
                continue

            effectors.append((locus, name))

    return effectors


def fetch_fasta(locus):
    """Download FASTA from UniProt using only the locus tag."""
    params = {"query": locus, "format": "fasta"}
    try:
        r = requests.get(UNIPROT_URL, params=params, timeout=30)
        r.raise_for_status()
    except Exception:
        return None

    text = r.text.strip()
    if not text.startswith(">"):
        return None
    return text + "\n"


def main():
    effectors = parse_effector_file(effector_list_path)
    print(f"Found {len(effectors)} effectors.")

    if os.path.exists(combined_fasta_path):
        os.remove(combined_fasta_path)
    if os.path.exists(failed_path):
        os.remove(failed_path)

    failed = []

    # fetch combined multi-FASTA
    with open(combined_fasta_path, "w") as out_faa:
        for locus, name in effectors:
            print(f"[fetch] {locus}  ({name})")
            fasta = fetch_fasta(locus)
            if fasta is None:
                print("  -> FAILED")
                failed.append((locus, name))
                continue

            out_faa.write(fasta)

    # failed list
    if failed:
        with open(failed_path, "w") as f:
            f.write("locus_tag\tgene_name\n")
            for locus, name in failed:
                f.write(f"{locus}\t{name}\n")
        print(f"{len(failed)} FAILED → see: {failed_path}")
    else:
        print("All effectors downloaded successfully.")


if __name__ == "__main__":
    main()