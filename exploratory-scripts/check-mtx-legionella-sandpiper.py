import gzip
import os
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

sandpiper_file = '/lisc/project/dome/pollak/gaehtgens/data/sandpiper/sandpiper1.1.0.globdb.csv.gz'
out_dir = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/metagenomic-samples'
os.makedirs(out_dir, exist_ok=True)

TEST_MODE = False
TEST_LINES = 10000000

NUM_WORKERS = cpu_count()
CHUNK_SIZE = 50000

print(f"Using {NUM_WORKERS} workers with chunk size {CHUNK_SIZE}")
print(f"SLURM_CPUS_PER_TASK: {os.environ.get('SLURM_CPUS_PER_TASK', 'not set')}")

def check_legionella(lines):
    samples = set()
    for line in lines:
        parts = line.strip().split('\t')
        if len(parts) < 3:
            continue
        
        sample = parts[0]
        taxonomy = parts[2]
        
        taxa = [t.strip() for t in taxonomy.split(';')]
        cleaned_taxa = [t[3:].lower() if len(t) > 3 and '__' in t[:3] else t.lower() for t in taxa]
        
        if any('legionella' in taxon for taxon in cleaned_taxa):
            samples.add(sample)
    
    return samples

legionella_samples = set()

with gzip.open(sandpiper_file, 'rt') as f:
    next(f)
    
    with Pool(NUM_WORKERS) as pool:
        pbar = tqdm(desc="Scanning for Legionella", unit=" lines")
        
        chunk = []
        pending_results = []
        
        for i, line in enumerate(f):
            if TEST_MODE and i >= TEST_LINES:
                break
            
            chunk.append(line)
            
            if len(chunk) >= CHUNK_SIZE:
                pending_results.append(pool.apply_async(check_legionella, (chunk,)))
                pbar.update(len(chunk))
                chunk = []
                
                if len(pending_results) >= NUM_WORKERS * 4:
                    legionella_samples.update(pending_results.pop(0).get())
        
        if chunk:
            pending_results.append(pool.apply_async(check_legionella, (chunk,)))
            pbar.update(len(chunk))
        
        for result in pending_results:
            legionella_samples.update(result.get())
        
        pbar.close()

print(f"\nFound {len(legionella_samples)} samples with Legionella")

with open(f'{out_dir}/legionella_samples.txt', 'w') as f:
    for sample in sorted(legionella_samples):
        f.write(f"{sample}\n")

print(f"Saved to {out_dir}/legionella_samples.txt")