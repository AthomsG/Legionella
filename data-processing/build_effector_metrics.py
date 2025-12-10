#!/usr/bin/env python3
"""Build coverage, similarity, and evalue matrices from DIAMOND results."""

import argparse
import csv
import os
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm 


def parse_args():
    p = argparse.ArgumentParser(description="Build effector metric matrices from DIAMOND results")
    p.add_argument(
        "--input-dir",
        default="/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/diamond",
        help="Directory with per-genome *.tsv DIAMOND output files",
    )
    p.add_argument(
        "--out-prefix",
        default="/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping/effector_metrics",
        help="Prefix for output TSVs (without extension)",
    )
    return p.parse_args()


def infer_genome_id(filename: str) -> str:
    """
    Infer genome ID from filename.
    Example:
      GCF_000008485.1_GCF_000008485.1_ASM848v1.tsv
    ->  GCF_000008485.1_GCF_000008485.1_ASM848v1
    """
    base = os.path.basename(filename)
    # Remove .tsv extension
    if base.endswith('.tsv'):
        return base[:-4]
    return os.path.splitext(base)[0]


def write_matrix(path, genomes, effectors, matrix, na_value="NA"):
    with open(path, "w", newline="") as out_fh:
        writer = csv.writer(out_fh, delimiter="\t")
        # header
        writer.writerow(["genome_id"] + effectors)
        # rows
        for g in genomes:
            row = [g]
            row_vals = matrix.get(g, {})
            for e in effectors:
                val = row_vals.get(e)
                row.append(val if val is not None else na_value)
            writer.writerow(row)


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)

    # Track best bitscore to decide which hit to keep
    best_bitscores = defaultdict(lambda: defaultdict(float))

    # Matrices:
    # coverage_matrix[genome][effector] = coverage (%)
    # similarity_matrix[genome][effector] = pident (%)
    # evalue_matrix[genome][effector] = evalue
    coverage_matrix = defaultdict(dict)
    similarity_matrix = defaultdict(dict)
    evalue_matrix = defaultdict(dict)

    all_effectors = set()

    tsv_files = sorted(input_dir.glob("*.tsv"))
    
    if not tsv_files:
        raise SystemExit(f"No .tsv files found in {input_dir}")

    print(f"Processing {len(tsv_files)} genome files...")

    for tsv_path in tqdm(tsv_files):
        genome_id = infer_genome_id(tsv_path.name)

        with tsv_path.open() as fh:
            reader = csv.reader(fh, delimiter="\t")
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue

                try:
                    effector_id = row[0]          # qseqid
                    pident = float(row[2])        # similarity (%)
                    length = float(row[3])        # alignment length
                    qlen = float(row[4])          # query length
                    evalue = float(row[6])
                    bitscore = float(row[7])
                except (IndexError, ValueError):
                    # Malformed line, skip
                    continue

                if qlen <= 0:
                    # avoid division by zero; skip weird lines
                    continue

                coverage = 100.0 * length / qlen

                # Only keep hit if bitscore is better
                if bitscore > best_bitscores[genome_id][effector_id]:
                    best_bitscores[genome_id][effector_id] = bitscore
                    coverage_matrix[genome_id][effector_id] = coverage
                    similarity_matrix[genome_id][effector_id] = pident
                    evalue_matrix[genome_id][effector_id] = evalue
                    all_effectors.add(effector_id)

    effector_list = sorted(all_effectors)
    genome_list = sorted(best_bitscores.keys())

    print(f"\nFound {len(genome_list)} genomes and {len(effector_list)} effectors")

    cov_path = f"{args.out_prefix}.coverage.tsv"
    sim_path = f"{args.out_prefix}.similarity.tsv"
    eval_path = f"{args.out_prefix}.evalue.tsv"

    write_matrix(cov_path, genome_list, effector_list, coverage_matrix)
    write_matrix(sim_path, genome_list, effector_list, similarity_matrix)
    write_matrix(eval_path, genome_list, effector_list, evalue_matrix)

    print(f"Wrote coverage matrix   -> {cov_path}")
    print(f"Wrote similarity matrix -> {sim_path}")
    print(f"Wrote evalue matrix     -> {eval_path}")


if __name__ == "__main__":
    main()
