import pandas as pd

path_to_ncbi_metadata = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/legionella_assemblies.tsv'
df = pd.read_csv(path_to_ncbi_metadata, delimiter='\t')

print(f"# assemblies: {df.shape[0]}")
print(f"Unique organisms {df['organism'].nunique()}")

print("\nValue counts:")
print(df['organism'].value_counts()[:15])

df['organism_2'] = df['organism'].fillna('').astype(str).apply(lambda s: ' '.join(s.split()[:2]) if s.strip() else s)
print(f"\nUnique aggreagted organisms {df['organism_2'].nunique()}")
print("\nValue counts (aggregated by first two names):")
print(df['organism_2'].value_counts()[:15])