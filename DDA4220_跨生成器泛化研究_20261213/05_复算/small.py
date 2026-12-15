"""CPU layer and epoch ablations on a fixed subset."""
import numpy as np
import torch
from cpu_features import B, read, save, rank, pilot_items, extract
from face_detection.models import build_head
from face_detection.tasks import task_indices,check_disjoint

torch.set_num_threads(6)
import sys
from cpu_features import O
expanded='--full' in sys.argv
prefix='extended_' if expanded else ''
items=pilot_items() if not expanded else [(r['source'],r['image_id'],None) for r in read(O/'pilot_ids.csv')]
splits={k:read(B/'data'/f'{k}.csv') for k in ['train','val','test']}
check_disjoint(splits)
for tag,split,src,n in [('tr_real','train','imdb_wiki',96),('tr_star','train','STARGAN',96),('tr_vq','train','taming_transformer_VQGAN',96),('val_real','val','imdb_wiki',200),('star','test','STARGAN',64),('vq','test','taming_transformer_VQGAN',64)]:
    rr=splits[split]
    if split=='train':
        allowed=task_indices(rr,'vqgan' if tag=='tr_vq' else 'stargan','train')
        rr=[rr[j] for j in allowed]
    chosen=sorted([r for r in rr if r['source']==src],key=lambda r:rank(r['sha256']))[:n]
    items.extend((tag,r['sha256'],B/'data'/r['path']) for r in chosen)
assert len(items)==872 and len(set(i for a,i,p in items))==872
if expanded:
    from expand import extra
    items.extend(extra())
    assert len(items)==1849 and len(set(h for a,h,path in items))==1849
save(prefix+'small_ids.csv',[dict(source=a,image_id=h) for a,h,p in items])

X,Z=extract(items)
torch.set_num_threads(3)
labels=np.array([a for a,h,p in items])
rows=[];preds=[]
def write_metrics(rep,seed,e,s):
    v=np.sort(s[labels=='val_real'])
    cutoff=np.nextafter(v[-3],np.inf)
    assert np.mean(v>=cutoff)<=.01
    info=dict(train=train,rep=rep,seed=seed,epoch=e)
    f=s[labels=='real']
    for name in ['star','vq','sd','palette','commercial']:
        u=s[labels==name];d=u[:,None]-f
        rows.append(dict(**info,source=name,auc=np.mean(d>0)+.5*np.mean(d==0),tpr=np.mean(u>=cutoff),fpr=np.mean(f>=cutoff),cutoff=cutoff))
    if e==100 or e==0:
        for (tag,h,p),score in zip(items,s):
            if not tag.startswith('tr_'):preds.append(dict(**info,source=tag,image_id=h,logit=score))
for train in ['star','vq']:
    mask=(labels=='tr_real')|(labels=='tr_'+train)
    yy=torch.tensor((labels[mask]=='tr_'+train).astype('float32'))
    for rep in ['final','final_norm','L18','L19','L20','L24','L19raw']:
        x=Z if rep.startswith('final') else X[:,int(rep[1:3])-1,:]
        if rep not in ['final','L19raw']:x=18*torch.nn.functional.normalize(x,dim=1)
        if rep=='L19raw':
            length=x.norm(dim=1).numpy()
            sign=1 if length[labels=='tr_'+train].mean()>length[labels=='tr_real'].mean() else -1
            write_metrics('norm_only',-1,0,(sign*length).astype(float))
        for seed in range(3):
            torch.manual_seed(seed);model=build_head('mlp',x.size(1),256)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            for epoch in range(1,201):
                loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x[mask]).flatten(),yy)
                assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();opt.step()
                if epoch in [1,5,10,25,50,75,100,150,200]:
                    with torch.no_grad():s=model(x).flatten().numpy().astype(float)
                    write_metrics(rep,seed,epoch,s)
        print(train,rep,flush=True)
save(prefix+'small_metrics.csv',rows);save(prefix+'small_predictions.csv',preds)
out=[]
for tr,rep,e,src in dict.fromkeys((r['train'],r['rep'],r['epoch'],r['source']) for r in rows):
    g=[r for r in rows if (r['train'],r['rep'],r['epoch'],r['source'])==(tr,rep,e,src)]
    d=dict(train=tr,rep=rep,epoch=e,source=src)
    for k in ['auc','tpr','fpr']:
        a=[r[k] for r in g];d[k]=np.mean(a);d[k+'_sd']=np.std(a,ddof=1) if len(g)>1 else ''
    out.append(d)
save(prefix+'small_summary.csv',out)
