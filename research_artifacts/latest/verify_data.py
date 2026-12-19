"""Recount all 72 C/A/T matrices from compressed synthetic decisions using Python 3."""
from pathlib import Path
from collections import Counter
import csv, lzma, hashlib
base=Path(__file__).resolve().parent
def verify():
    manifest=base/'SHA256SUMS.txt'
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            digest,path=line.split('  ',1)
            if hashlib.sha256((base/path).read_bytes()).hexdigest()!=digest:
                raise ValueError('Modified file: '+path)
        print('All file hashes match.')
    for sample,expected_total,onsets,filename in (
        ('primary',566005,83,'OPERATING_POINT_COMPARISON.csv'),
        ('extension',2201997,93,'V26_EXTENSION_POOLED_METRICS.csv')):
        counts=Counter()
        with (base/'results'/filename).open(newline='') as f:
            expected={(r['panel'],r['condition'],r['rule']):tuple(int(r[k]) for k in ('TP','FP','TN','FN')) for r in csv.DictReader(f) if r['rule'] in 'CAT'}
        total=events=0
        for panel in 'KV':
            with lzma.open(base/'data'/f'{sample}_{panel}.csv.xz','rt',newline='') as f:
                rows=csv.reader(f)
                if next(rows)!='panel seed density rep step case y C A T'.split():raise ValueError('Schema')
                for p,seed,density,rep,step,case,y,c,a,t in rows:
                    if p!=panel or case not in ('clean','iid','ar','bias','iidhold','burst') or any(x not in ('0','1') for x in (c,a,t,y)):
                        raise ValueError((p,seed,step,case))
                    total+=1
                    events+=rep=='0' and y=='1'
                    for rule,value in zip('CAT',(c,a,t)):
                        counts[p,case,rule,y+value]+=1
        if (total,events,len(expected))!=(expected_total,onsets,36):raise ValueError((total,events,len(expected)))
        for key,ref in expected.items():
            actual=tuple(counts[key+(k,)] for k in ('11','01','00','10'))
            if actual!=ref:raise ValueError((key,ref,actual))
        print(f'{sample}: {total:,} decisions, {events} clean onsets, 36/36 matrices matched')
if __name__=='__main__':verify()
