import pandas as pd

path_to_taxonomy = '/lisc/opt/mirror/globdb/r226/taxonomy/globdb_r226_taxonomy.tsv'
df_taxonomy = pd.read_csv(path_to_taxonomy, delimiter='\t')

# how many genomes are in GlobDB?
print(f"GlobDB contains {df_taxonomy.shape[0]} genomes")

# which genomes are from the Legionella genus (GlobDB dereplicates)
matches = df_taxonomy['genus'].str.contains('legionella', case=False, na=False) # GTDB contains ~1.2k so lets use those instead

print(f"GlobDB contains {matches.sum()} Legionella genus genomes")
print(df_taxonomy.loc[matches, 'genus'].unique())