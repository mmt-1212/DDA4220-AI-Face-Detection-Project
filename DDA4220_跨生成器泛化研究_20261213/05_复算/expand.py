"""Extract extra external originals in deterministic interleaved order."""
from cpu_features import O, P, read, save, rank, seen, sha, extract, torch

def extra():
    used=set(seen)
    pilot={r['image_id'] for r in read(O/'pilot_ids.csv')}
    pools={}
    for src in ['sd','palette','commercial']:
        pool={}
        for r in read(P/(src+'.csv')):
            if r['Target']!='1':continue
            path=P/r['Image Path']
            h=sha(path)
            if h not in used:pool[h]=path
        used.update(pool)
        pools[src]=[(src,h,pool[h]) for h in sorted(pool,key=rank) if h not in pilot]
    assert list(map(len,pools.values()))==[436,436,105]
    return [arr[i] for i in range(436) for arr in pools.values() if i<len(arr)]

if __name__=='__main__':
    torch.set_num_threads(6)
    items=extra()
    save('extra_ids.csv',[dict(source=a,image_id=h) for a,h,path in items])
    manifest=[r for r in read(O/'pilot_ids.csv') if r['source']!='real']+read(O/'extra_ids.csv')
    assert len({r['image_id'] for r in manifest})==1169
    save('external_manifest.csv',manifest)
    extract(items)
