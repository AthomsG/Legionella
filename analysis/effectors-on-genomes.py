import pandas as pd
import argparse
import re

# Default file paths
DATA_DIR = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping"
SIMILARITY_FILE = f"{DATA_DIR}/effector_metrics.similarity.tsv"
COVERAGE_FILE = f"{DATA_DIR}/effector_metrics.coverage.tsv"
EVALUE_FILE = f"{DATA_DIR}/effector_metrics.evalue.tsv"
ASSEMBLIES_FILE = "/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/legionella_assemblies.tsv"

# Default thresholds
DEFAULT_MIN_SIMILARITY = 90.0
DEFAULT_MIN_COVERAGE = 80
DEFAULT_MAX_EVALUE = 1e-30
DEFAULT_MAX_EFFECTORS = 10

def load_effector_data(similarity_file, coverage_file, evalue_file):
    """Load all three effector metric files"""
    print("Loading effector data...")
    df_sim = pd.read_csv(similarity_file, sep='\t', index_col=0)
    df_cov = pd.read_csv(coverage_file, sep='\t', index_col=0)
    df_eval = pd.read_csv(evalue_file, sep='\t', index_col=0)
    return df_sim, df_cov, df_eval

def apply_thresholds(df_sim, df_cov, df_eval, min_sim, min_cov, max_eval):
    """Apply thresholds to determine effector presence/absence"""
    presence = (
        (df_sim >= min_sim) & 
        (df_cov >= min_cov) & 
        (df_eval <= max_eval)
    )
    presence = presence.fillna(False)
    return presence

def extract_accession(genome_name):
    """Extract accession from genome name like 'GCF_000008485.1_GCF_000008485.1_ASM848v1_genomic.genes.faa'"""
    # Extract the first accession pattern (GCF_XXXXXXXXX.X)
    match = re.match(r'(GCF_\d+\.\d+)', genome_name)
    if match:
        return match.group(1)
    return None

def load_assemblies(assemblies_file):
    """Load assembly metadata"""
    print(f"\nLoading assembly metadata from {assemblies_file}...")
    df_assemblies = pd.read_csv(assemblies_file, sep='\t')
    print(f"  Loaded {len(df_assemblies)} assemblies")
    return df_assemblies

def find_low_effector_genomes(presence_matrix, max_effectors):
    """Find genomes with fewer than the specified number of effectors"""
    effectors_per_genome = presence_matrix.sum(axis=1)
    low_effector_genomes = effectors_per_genome[effectors_per_genome < max_effectors]
    return low_effector_genomes.sort_values()

def map_to_organisms(low_effector_genomes, df_assemblies):
    """Map genome names to organism names"""
    results = []
    
    for genome_name, n_effectors in low_effector_genomes.items():
        accession = extract_accession(genome_name)
        
        if accession:
            # Find matching organism
            match = df_assemblies[df_assemblies['accession'] == accession]
            if not match.empty:
                organism = match.iloc[0]['organism']
                results.append({
                    'genome_name': genome_name,
                    'accession': accession,
                    'n_effectors': n_effectors,
                    'organism': organism
                })
            else:
                results.append({
                    'genome_name': genome_name,
                    'accession': accession,
                    'n_effectors': n_effectors,
                    'organism': 'NOT FOUND'
                })
        else:
            results.append({
                'genome_name': genome_name,
                'accession': 'PARSE ERROR',
                'n_effectors': n_effectors,
                'organism': 'PARSE ERROR'
            })
    
    return pd.DataFrame(results)

def main():
    parser = argparse.ArgumentParser(
        description='Find genomes with few effectors and map to organism names'
    )
    parser.add_argument('--min-similarity', type=float, default=DEFAULT_MIN_SIMILARITY,
                        help=f'Minimum similarity threshold (default: {DEFAULT_MIN_SIMILARITY})')
    parser.add_argument('--min-coverage', type=float, default=DEFAULT_MIN_COVERAGE,
                        help=f'Minimum coverage threshold (default: {DEFAULT_MIN_COVERAGE})')
    parser.add_argument('--max-evalue', type=float, default=DEFAULT_MAX_EVALUE,
                        help=f'Maximum e-value threshold (default: {DEFAULT_MAX_EVALUE})')
    parser.add_argument('--max-effectors', type=int, default=DEFAULT_MAX_EFFECTORS,
                        help=f'Maximum number of effectors to filter (default: {DEFAULT_MAX_EFFECTORS})')
    parser.add_argument('--output', type=str, default=None,
                        help='Output TSV file for results (optional)')
    
    args = parser.parse_args()
    
    # Load effector data
    df_sim, df_cov, df_eval = load_effector_data(
        SIMILARITY_FILE, COVERAGE_FILE, EVALUE_FILE
    )
    
    # Apply thresholds
    print(f"\nApplying thresholds:")
    print(f"  Minimum similarity: {args.min_similarity}%")
    print(f"  Minimum coverage:   {args.min_coverage}%")
    print(f"  Maximum e-value:    {args.max_evalue}")
    
    presence_matrix = apply_thresholds(
        df_sim, df_cov, df_eval,
        args.min_similarity, args.min_coverage, args.max_evalue
    )
    
    # Find genomes with few effectors
    print(f"\nFinding genomes with < {args.max_effectors} effectors...")
    low_effector_genomes = find_low_effector_genomes(presence_matrix, args.max_effectors)
    print(f"  Found {len(low_effector_genomes)} genomes")
    
    if len(low_effector_genomes) == 0:
        print("\nNo genomes found with fewer than the specified number of effectors.")
        return
    
    # Load assembly metadata
    df_assemblies = load_assemblies(ASSEMBLIES_FILE)
    
    # Map to organism names
    print("\nMapping to organism names...")
    results_df = map_to_organisms(low_effector_genomes, df_assemblies)
    
    # Display results
    print(f"\n{'='*80}")
    print(f"GENOMES WITH < {args.max_effectors} EFFECTORS")
    print(f"{'='*80}\n")
    
    for _, row in results_df.iterrows():
        print(f"{row['n_effectors']:3d} effectors | {row['accession']:20s} | {row['organism']}")
    
    print(f"\n{'='*80}\n")
    
    # Save to file if requested
    if args.output:
        results_df.to_csv(args.output, sep='\t', index=False)
        print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()