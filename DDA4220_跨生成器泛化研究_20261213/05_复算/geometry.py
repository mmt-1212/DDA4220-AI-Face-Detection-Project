from pathlib import Path
import csv,hashlib
import numpy as np
O=Path(__file__).resolve().parent
with (O/'small_ids.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))[:544]
ys=np.array([r['source'] for r in rows])
blocks=[]
for i in range(0,len(rows),8):
    h=hashlib.sha256(('DDA4220-20261213-'+''.join(r['image_id'] for r in rows[i:i+8])).encode()).hexdigest()
    with np.load(O/'pilot_cache'/(h+'.npz')) as d:blocks.append(d['x'])
x=np.concatenate(blocks).astype(float)
x/=np.linalg.norm(x,axis=-1,keepdims=True)
def stats(a):
    z=x[ys==a];return z.mean(0),np.var(z,axis=0).sum(-1)
r,v=stats('tr_real');a,b=stats('tr_star');c,d=stats('tr_vq')
ds=a-r;dv=c-r
ns=np.linalg.norm(ds,axis=1);nv=np.linalg.norm(dv,axis=1)
cos=(ds*dv).sum(1)/(ns*nv)
with (O/'geometry.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['layer','cos','star_separation','vq_separation'])
    for j in range(24):
        row=[j+1,cos[j],ns[j]/np.sqrt(v[j]+b[j]),nv[j]/np.sqrt(v[j]+d[j])]
        w.writerow(row)
        if j+1 in (1,18,19,20,24):print(*row)
