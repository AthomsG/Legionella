import pandas as pd

path_to_assembly_metadata = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/legionella_assemblies.tsv'
df = pd.read_csv(path_to_assembly_metadata, delimiter='\t')



# print(df)
# print(df.columns)

# print(df.organism.unique())
# print([i.split(' ')[:2] for i in df.organism.unique()])


'''
Here I want to have get the distribution of genes per genomes. Use figsize (4, 3) edgecolor='white'
and log(y). You can find the prodigal output here:

[gaehtgens@login02 pollak]$ ls /lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/prodigal | head -n 3
GCF_000008485.1_GCF_000008485.1_ASM848v1_genomic.genes.faa.gz
GCF_000048645.1_GCF_000048645.1_ASM4864v1_genomic.genes.faa.gz
GCF_000048665.1_GCF_000048665.1_ASM4866v1_genomic.genes.faa.gz
[gaehtgens@login02 pollak]$ zcat /lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/prodigal/GCF_000008485.1_GCF_000008485.1_ASM848v1_genomic.genes.faa.gz | head -n 3
>NC_002942.5_1 # 654 # 2012 # 1 # ID=1_1;partial=00;start_type=GTG;rbs_motif=AGGAG;rbs_spacer=5-10bp;gc_cont=0.377
MSTTAWQKCLGLLQDEFSAQQFNTWLRPLQAYMDEQRLILLAPNRFVVDWVRKHFFSRIE
ELIKQFSGDDIKAISIEVGSKPVEAVDTPAETIVTSSSTAPLKSAPKKAVDYKSSHLNKK
'''