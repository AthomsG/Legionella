import gzip
import os
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

sandpiper_file = '/lisc/project/dome/pollak/gaehtgens/data/sandpiper/sandpiper1.1.0.globdb.csv.gz'
out_dir = '/lisc/project/dome/pollak/gaehtgens/data/legionella-genomes/sandpiper'

os.makedirs(out_dir, exist_ok=True)

NUM_WORKERS = cpu_count()
CHUNK_SIZE = 50000

print(f"Using {NUM_WORKERS} workers")

def check_legionella_chunk(lines):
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

print("Step 1: Finding Legionella samples...")
target_samples = set()

with gzip.open(sandpiper_file, 'rt') as f:
    header = next(f).strip()
    
    with Pool(NUM_WORKERS) as pool:
        pbar = tqdm(desc="Scanning for Legionella", unit=" lines")
        
        chunk = []
        pending_results = []
        
        for line in f:
            chunk.append(line)
            
            if len(chunk) >= CHUNK_SIZE:
                pending_results.append(pool.apply_async(check_legionella_chunk, (chunk,)))
                pbar.update(len(chunk))
                chunk = []
                
                if len(pending_results) >= NUM_WORKERS * 4:
                    target_samples.update(pending_results.pop(0).get())
        
        if chunk:
            pending_results.append(pool.apply_async(check_legionella_chunk, (chunk,)))
            pbar.update(len(chunk))
        
        for result in pending_results:
            target_samples.update(result.get())
        
        pbar.close()

print(f"\nFound {len(target_samples)} samples with Legionella")

print("\nStep 2: Extracting sample data...")
sample_data = {sample: [] for sample in target_samples}

def process_chunk(lines):
    chunk_data = {}
    for line in lines:
        parts = line.strip().split('\t')
        if len(parts) < 3:
            continue
        
        sample = parts[0]
        if sample in target_samples:
            if sample not in chunk_data:
                chunk_data[sample] = []
            chunk_data[sample].append(line.strip())
    
    return chunk_data

with gzip.open(sandpiper_file, 'rt') as f:
    next(f)
    
    with Pool(NUM_WORKERS) as pool:
        pbar = tqdm(desc="Extracting sample data", unit=" lines")
        
        chunk = []
        pending_results = []
        
        for line in f:
            chunk.append(line)
            
            if len(chunk) >= CHUNK_SIZE:
                pending_results.append(pool.apply_async(process_chunk, (chunk,)))
                pbar.update(len(chunk))
                chunk = []
                
                if len(pending_results) >= NUM_WORKERS * 4:
                    result = pending_results.pop(0).get()
                    for sample, lines in result.items():
                        sample_data[sample].extend(lines)
        
        if chunk:
            pending_results.append(pool.apply_async(process_chunk, (chunk,)))
            pbar.update(len(chunk))
        
        for result_future in pending_results:
            result = result_future.get()
            for sample, lines in result.items():
                sample_data[sample].extend(lines)
        
        pbar.close()

print("\nWriting sample files...")
for sample, lines in tqdm(sample_data.items(), desc="Writing files"):
    if lines:
        with open(f'{out_dir}/{sample}.tsv', 'w') as f:
            f.write(header + '\n')
            for line in lines:
                f.write(line + '\n')

print(f"\nDone. Files saved in {out_dir}")
print(f"Total samples with data: {sum(1 for lines in sample_data.values() if lines)}")