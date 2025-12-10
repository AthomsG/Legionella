#!/usr/bin/env python

import os
import requests
from requests.exceptions import RequestException
from tqdm import tqdm

# output dir
outdir = "/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes"
os.makedirs(outdir, exist_ok=True)

summary_url = "https://ftp.ncbi.nlm.nih.gov/genomes/refseq/assembly_summary_refseq.txt"

print("downloading assembly_summary_refseq.txt ...")
r = requests.get(summary_url, timeout=60)
r.raise_for_status()
lines = r.text.splitlines()

assemblies = []

# parse summary for legionella assemblies
for line in lines:
    if line.startswith("#"):
        continue
    cols = line.split("\t")
    if len(cols) < 20:
        continue

    acc = cols[0]
    organism = cols[7]
    ftp = cols[19]

    if "legionella" not in organism.lower():
        continue
    if not ftp or ftp == "na":
        continue

    asm_name = ftp.rsplit("/", 1)[-1]
    url = f"{ftp}/{asm_name}_genomic.fna.gz"
    outpath = os.path.join(outdir, f"{acc}_{asm_name}_genomic.fna.gz")

    assemblies.append((acc, organism, url, outpath))

print(f"found {len(assemblies)} legionella assemblies")

# write metadata
tsv_path = os.path.join(outdir, "legionella_assemblies.tsv")
with open(tsv_path, "w") as tsv:
    tsv.write("accession\torganism\turl\n")
    for acc, organism, url, _ in assemblies:
        tsv.write(f"{acc}\t{organism}\t{url}\n")

print(f"wrote metadata to {tsv_path}")

failed = []

# download genomes
for acc, organism, url, outpath in tqdm(assemblies, desc="downloading genomes", unit="genome"):
    if os.path.exists(outpath):
        continue
    try:
        resp = requests.get(url, stream=True, timeout=120)
        resp.raise_for_status()
    except RequestException as e:
        failed.append((acc, str(e)))
        continue

    with open(outpath, "wb") as f:
        for chunk in resp.iter_content(8192):
            if chunk:
                f.write(chunk)

print("done.")

if failed:
    print(f"{len(failed)} downloads failed:")
    for acc, msg in failed:
        print(acc, "->", msg.split("\n")[0])