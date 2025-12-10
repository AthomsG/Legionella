import os

taxonomy_file = '/lisc/opt/mirror/globdb/r226/taxonomy/globdb_r226_taxonomy.tsv'
proteins_file = '/lisc/opt/mirror/globdb/r226/combined_files/globdb_r226_all_prot.faa'
output_dir = '/lisc/project/dome/pollak/gaehtgens/Legionella-Project/outputs/exploratory-scripts'
output_file = os.path.join(output_dir, 'ecoli_proteins.faa')

os.makedirs(output_dir, exist_ok=True)

ecoli_genome_id = None

with open(taxonomy_file) as f:
    next(f)
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 8:
            continue
        
        genome_id = parts[0]
        species = parts[7]
        
        if 'escherichia' in species.lower() and 'coli' in species.lower():
            ecoli_genome_id = genome_id
            print(f"Found E. coli genome: {genome_id}")
            print(line.strip())
            break

if ecoli_genome_id is None:
    print("E. coli genome not found")
    exit(1)

print(f"\nExtracting proteins for {ecoli_genome_id}...")

with open(proteins_file) as infile, open(output_file, 'w') as outfile:
    writing = False
    count = 0
    
    for line in infile:
        if line.startswith('>'):
            genome = line[1:].split('___')[0]
            
            if genome == ecoli_genome_id:
                writing = True
                count += 1
                outfile.write(line)
            elif writing:
                break
        elif writing:
            outfile.write(line)

print(f"Extracted {count} proteins to {output_file}")
