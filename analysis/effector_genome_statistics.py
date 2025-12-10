import pandas as pd
import numpy as np
import argparse
import matplotlib.pyplot as plt
import os

# Default file paths
DATA_DIR = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/data-processing/effector-mapping"
SIMILARITY_FILE = f"{DATA_DIR}/effector_metrics.similarity.tsv"
COVERAGE_FILE = f"{DATA_DIR}/effector_metrics.coverage.tsv"
EVALUE_FILE = f"{DATA_DIR}/effector_metrics.evalue.tsv"
PLOTS_DIR = "/lisc/project/dome/pollak/gaehtgens/Legionella-Project/analysis/phylo-tree/plots"

# Default thresholds
DEFAULT_MIN_SIMILARITY = 90.0
DEFAULT_MIN_COVERAGE = 80
DEFAULT_MAX_EVALUE = 1e-30

def load_effector_data(similarity_file, coverage_file, evalue_file):
    """Load all three effector metric files"""
    print("Loading effector data...")
    df_sim = pd.read_csv(similarity_file, sep='\t', index_col=0)
    df_cov = pd.read_csv(coverage_file, sep='\t', index_col=0)
    df_eval = pd.read_csv(evalue_file, sep='\t', index_col=0)
    
    print(f"  Similarity: {df_sim.shape[0]} genomes × {df_sim.shape[1]} effectors")
    print(f"  Coverage:   {df_cov.shape[0]} genomes × {df_cov.shape[1]} effectors")
    print(f"  E-value:    {df_eval.shape[0]} genomes × {df_eval.shape[1]} effectors")
    
    return df_sim, df_cov, df_eval

def apply_thresholds(df_sim, df_cov, df_eval, min_sim, min_cov, max_eval):
    """Apply thresholds to determine effector presence/absence"""
    print(f"\nApplying thresholds:")
    print(f"  Minimum similarity: {min_sim}%")
    print(f"  Minimum coverage:   {min_cov}%")
    print(f"  Maximum e-value:    {max_eval}")
    
    # Create boolean matrix for presence/absence
    # Effector is present if ALL conditions are met
    presence = (
        (df_sim >= min_sim) & 
        (df_cov >= min_cov) & 
        (df_eval <= max_eval)
    )
    
    # Handle NaN values as absence
    presence = presence.fillna(False)
    
    return presence

def calculate_statistics(presence_matrix):
    """Calculate effector statistics"""
    n_genomes = len(presence_matrix)
    n_effectors = len(presence_matrix.columns)
    
    print(f"\n{'='*60}")
    print(f"EFFECTOR STATISTICS")
    print(f"{'='*60}")
    print(f"\nDataset size:")
    print(f"  Total genomes:   {n_genomes}")
    print(f"  Total effectors: {n_effectors}")
    
    # Count effectors per genome
    effectors_per_genome = presence_matrix.sum(axis=1)
    print(f"\nEffectors per genome:")
    print(f"  Mean:   {effectors_per_genome.mean():.2f}")
    print(f"  Median: {effectors_per_genome.median():.2f}")
    print(f"  Min:    {effectors_per_genome.min()}")
    print(f"  Max:    {effectors_per_genome.max()}")
    print(f"  Std:    {effectors_per_genome.std():.2f}")
    
    # Count genomes per effector
    genomes_per_effector = presence_matrix.sum(axis=0)
    
    # Core effectors (present in all genomes)
    core_effectors = genomes_per_effector[genomes_per_effector == n_genomes]
    print(f"\nCore effectors (present in all genomes):")
    print(f"  Count: {len(core_effectors)}")
    if len(core_effectors) > 0:
        print(f"  Effectors: {', '.join(core_effectors.index.tolist())}")
    
    # Unique effectors (present in only one genome)
    unique_effectors = genomes_per_effector[genomes_per_effector == 1]
    print(f"\nUnique effectors (present in only one genome):")
    print(f"  Count: {len(unique_effectors)}")
    
    # Rare effectors (present in < 5% of genomes)
    rare_threshold = max(1, int(0.05 * n_genomes))
    rare_effectors = genomes_per_effector[genomes_per_effector <= rare_threshold]
    print(f"\nRare effectors (present in ≤{rare_threshold} genomes, ≤5%):")
    print(f"  Count: {len(rare_effectors)}")
    
    # Common effectors (present in > 95% of genomes)
    common_threshold = int(0.95 * n_genomes)
    common_effectors = genomes_per_effector[genomes_per_effector >= common_threshold]
    print(f"\nCommon effectors (present in ≥{common_threshold} genomes, ≥95%):")
    print(f"  Count: {len(common_effectors)}")
    if len(common_effectors) > 0 and len(common_effectors) <= 20:
        print(f"  Effectors: {', '.join(common_effectors.index.tolist())}")
    
    # Distribution of effector prevalence
    print(f"\nEffector prevalence distribution:")
    bins = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    bin_labels = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']
    prevalence = genomes_per_effector / n_genomes
    for i, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
        count = ((prevalence > low) & (prevalence <= high)).sum()
        print(f"  {bin_labels[i]:10s}: {count:4d} effectors")
    
    print(f"\n{'='*60}\n")
    
    return {
        'n_genomes': n_genomes,
        'n_effectors': n_effectors,
        'effectors_per_genome': effectors_per_genome,
        'genomes_per_effector': genomes_per_effector,
        'core_effectors': core_effectors,
        'unique_effectors': unique_effectors,
        'rare_effectors': rare_effectors,
        'common_effectors': common_effectors
    }

def plot_distributions(presence_matrix, df_sim, df_cov, df_eval, output_dir):
    """Create distribution plots"""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nCreating distribution plots in {output_dir}...")
    
    # 1. Distribution of effectors per genome
    plt.figure(figsize=(4, 3))
    effectors_per_genome = presence_matrix.sum(axis=1)
    plt.hist(effectors_per_genome, bins=30, edgecolor='white')
    plt.xlabel('Number of Effectors')
    plt.ylabel('Number of Genomes')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/effectors_per_genome.png", dpi=300)
    plt.close()
    print("  ✓ Saved effectors_per_genome plot")
    
    # 2. Distribution of genome prevalence per effector
    plt.figure(figsize=(4, 3))
    genomes_per_effector = presence_matrix.sum(axis=0)
    prevalence = (genomes_per_effector / len(presence_matrix)) * 100
    plt.hist(prevalence, bins=30, edgecolor='white')
    plt.xlabel('Percentage of Genomes (%)')
    plt.ylabel('Number of Effectors')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/effector_prevalence.png", dpi=300)
    plt.close()
    print("  ✓ Saved effector_prevalence plot")
    
    # 3. Distribution of E-values (log-log scale)
    plt.figure(figsize=(4, 3))
    eval_values = df_eval.values.flatten()
    eval_values = eval_values[~np.isnan(eval_values)]
    eval_values = eval_values[eval_values > 0]  # Remove zeros for log scale
    plt.hist(eval_values, bins=np.logspace(np.log10(eval_values.min()), 
                                            np.log10(eval_values.max()), 50),
             edgecolor='white')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('E-value')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/evalue_distribution.png", dpi=300)
    plt.close()
    print("  ✓ Saved evalue_distribution plot")
    
    # 4. Distribution of Coverage (log y-axis)
    plt.figure(figsize=(4, 3))
    cov_values = df_cov.values.flatten()
    cov_values = cov_values[~np.isnan(cov_values)]
    plt.hist(cov_values, bins=50, edgecolor='white')
    plt.yscale('log')
    plt.xlabel('Coverage (%)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/coverage_distribution.png", dpi=300)
    plt.close()
    print("  ✓ Saved coverage_distribution plot")
    
    # 5. Distribution of Similarity (log y-axis)
    plt.figure(figsize=(4, 3))
    sim_values = df_sim.values.flatten()
    sim_values = sim_values[~np.isnan(sim_values)]
    plt.hist(sim_values, bins=50, edgecolor='white')
    plt.yscale('log')
    plt.xlabel('Similarity (%)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/similarity_distribution.png", dpi=300)
    plt.close()
    print("  ✓ Saved similarity_distribution plot")
    
    print(f"\nAll plots saved to {output_dir}/")

def main():
    parser = argparse.ArgumentParser(
        description='Calculate effector presence/absence statistics across genomes'
    )
    parser.add_argument('--min-similarity', type=float, default=DEFAULT_MIN_SIMILARITY,
                        help=f'Minimum similarity threshold (default: {DEFAULT_MIN_SIMILARITY})')
    parser.add_argument('--min-coverage', type=float, default=DEFAULT_MIN_COVERAGE,
                        help=f'Minimum coverage threshold (default: {DEFAULT_MIN_COVERAGE})')
    parser.add_argument('--max-evalue', type=float, default=DEFAULT_MAX_EVALUE,
                        help=f'Maximum e-value threshold (default: {DEFAULT_MAX_EVALUE})')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file for detailed results (optional)')
    
    args = parser.parse_args()
    
    # Load data
    df_sim, df_cov, df_eval = load_effector_data(
        SIMILARITY_FILE, COVERAGE_FILE, EVALUE_FILE
    )
    
    # Apply thresholds
    presence_matrix = apply_thresholds(
        df_sim, df_cov, df_eval,
        args.min_similarity, args.min_coverage, args.max_evalue
    )
    
    # Calculate statistics
    stats = calculate_statistics(presence_matrix)
    
    # Create distribution plots
    plot_distributions(presence_matrix, df_sim, df_cov, df_eval, PLOTS_DIR)
    
    # Save detailed results if requested
    if args.output:
        print(f"Saving detailed results to {args.output}")
        with open(args.output, 'w') as f:
            f.write("# Effector Genome Statistics\n")
            f.write(f"# Thresholds: similarity≥{args.min_similarity}%, "
                   f"coverage≥{args.min_coverage}%, e-value≤{args.max_evalue}\n\n")
            
            f.write("## Effectors per genome\n")
            stats['effectors_per_genome'].to_csv(f, sep='\t', header=['n_effectors'])
            
            f.write("\n## Genomes per effector\n")
            stats['genomes_per_effector'].to_csv(f, sep='\t', header=['n_genomes'])
            
            f.write("\n## Presence/Absence Matrix\n")
            presence_matrix.astype(int).to_csv(f, sep='\t')
        
        print(f"Results saved!")

if __name__ == '__main__':
    main()
