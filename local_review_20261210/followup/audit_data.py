"""Audit all main images, and fit small probes without touching main experiments."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, JpegImagePlugin
from scipy.fft import dctn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from face_detection import common
from face_detection.tasks import task_indices,test_indices,source_kind,check_disjoint
DATA=ROOT.parent/'midterm/01期中数据集'


def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def inspect(item):
    split,row=item
    content=(DATA/row['path']).read_bytes()
    assert hashlib.sha256(content).hexdigest()==row['sha256']
    with Image.open(io.BytesIO(content)) as im:
        w,h=im.size
        qt=getattr(im,'quantization',{})
        qtsig=hashlib.sha256(json.dumps(qt,sort_keys=True).encode()).hexdigest()[:16] if qt else 'none'
        metadata=dict(format=im.format,mode=im.mode,width=w,height=h,aspect=w/h,
            center_crop_area_fraction=min(w,h)/max(w,h),file_bytes=len(content),
            bytes_per_pixel=len(content)/(w*h),jpeg_subsampling=JpegImagePlugin.get_sampling(im) if im.format=='JPEG' else -1,
            quantization_signature=qtsig,quantization_mean=float(np.mean([x for t in qt.values() for x in t])) if qt else 0,
            exif_present=int(bool(im.info.get('exif'))),icc_present=int(bool(im.info.get('icc_profile'))))
        rgb=im.convert('RGB');pix=np.asarray(rgb)
        decoded_hash=hashlib.sha256(f'{w},{h},'.encode()+pix.tobytes()).hexdigest()
        # All pixel probes use the same center crop and size; no file/header inputs.
        side=min(w,h);box=((w-side)//2,(h-side)//2,(w+side)//2,(h+side)//2)
        crop=rgb.crop(box).resize((128,128),Image.Resampling.BICUBIC)
        a=np.asarray(crop,dtype=np.float32)/255
        gray=a@np.array([.299,.587,.114],dtype=np.float32)
        dx=np.diff(gray,axis=1);dy=np.diff(gray,axis=0)
        lap=-4*gray[1:-1,1:-1]+gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]
        border=np.concatenate([gray[:8].ravel(),gray[-8:].ravel(),gray[:, :8].ravel(),gray[:, -8:].ravel()])
        pixels=dict(luma_mean=float(gray.mean()),luma_std=float(gray.std()),
            grad_mean=float((np.abs(dx).mean()+np.abs(dy).mean())/2),laplacian_std=float(lap.std()),
            dark_fraction=float((gray<.05).mean()),light_fraction=float((gray>.95).mean()),
            border_mean=float(border.mean()),border_std=float(border.std()),
            border_center_difference=float(border.mean()-gray[32:96,32:96].mean()))
        for i,c in enumerate('rgb'):
            pixels[c+'_mean']=float(a[:,:,i].mean());pixels[c+'_std']=float(a[:,:,i].std())
        block=dctn(np.asarray(rgb.convert('L').resize((32,32),Image.Resampling.LANCZOS)),norm='ortho')[:8,:8].ravel()
        bits=block>np.median(block[1:]);phash=int.from_bytes(np.packbits(bits).tobytes(),'big')
    return dict(split=split,image_id=row['sha256'],source=source_kind(row['source']),target=int(row['Target']),
        decoded_sha256=decoded_hash,phash64=f'{phash:016x}',source_group_id=row.get('source_group_id',''),**metadata,**pixels)


def probe(frame,source_rows,columns,name,categorical):
    output=[]
    for task in ['both','stargan','vqgan']:
        inds={s:task_indices(source_rows[s],task,s) for s in ['train','val']}
        matrices={s:frame[frame.split==s].reset_index(drop=True) for s in ['train','val','test']}
        train=matrices['train'].iloc[inds['train']]
        val=matrices['val'].iloc[inds['val']]
        transforms=[]
        numeric=[c for c in columns if c not in categorical]
        if numeric:transforms.append(('numeric',make_pipeline(SimpleImputer(),StandardScaler()),numeric))
        if categorical:transforms.append(('categorical',OneHotEncoder(handle_unknown='ignore'),categorical))
        model=make_pipeline(ColumnTransformer(transforms),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=0))
        model.fit(train[columns],train.target)
        vs=model.decision_function(val[columns]);vy=val.target.to_numpy()
        # Prespecified validation balanced-accuracy objective; project tie rule.
        best=None
        for t in np.r_[-np.inf,np.unique(vs),np.inf]:
            pred=vs>=t;tn,fp,fn,tp=confusion_matrix(vy,pred,labels=[0,1]).ravel()
            k=((tp/(tp+fn)+tn/(tn+fp))/2,-fp/(tn+fp),-abs(t))
            if best is None or k>best[0]:best=(k,t)
        cutoff=best[1]
        targets=['all'] if task=='both' else [task,('vqgan' if task=='stargan' else 'stargan')]
        for target in targets:
            ix=test_indices(source_rows['test'],target);test=matrices['test'].iloc[ix]
            score=model.decision_function(test[columns]);y=test.target.to_numpy();pred=score>=cutoff
            tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
            output.append(dict(probe=name,task=task,test_fake_source=target,n_train=len(train),n_val=len(val),n_test=len(test),
                acc=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),auc=roc_auc_score(y,score),
                tpr=tp/(tp+fn),fpr=fp/(tn+fp),threshold=float(cutoff)))
    return output


def main():
    rows={s:common.read_rows(DATA,s) for s in ['train','val','test']}
    check_disjoint(rows)
    protocol=dict(scope='all 12000 main images, original encoded files',
        probes=['header_only','pixel_summary_only'],fit='original training split only; choose cutoff on original validation balanced accuracy',
        interpretation='Header probes diagnose source confounding; CLIP does not read headers. Pixel probes show a possible easy cue, not causal proof.',
        near_duplicate='64bit perceptual hash, cross-split Hamming <=4; candidates only, no claim of identity or duplicate without inspection')
    (OUT/'data_audit_protocol.json').write_text(json.dumps(protocol,indent=2))
    data=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,r in enumerate(pool.map(inspect,[(s,r) for s in rows for r in rows[s]])):
            data.append(r)
            if (i+1)%2000==0:print('Inspected',i+1,flush=True)
    assert len(data)==12000
    write_csv(OUT/'image_audit.csv',data)
    categorical=['format','mode','jpeg_subsampling','quantization_signature','exif_present','icc_present']
    numeric=['width','height','aspect','center_crop_area_fraction','file_bytes','bytes_per_pixel','quantization_mean']
    pixelcols=['luma_mean','luma_std','grad_mean','laplacian_std','dark_fraction','light_fraction','border_mean','border_std','border_center_difference']+[c+suffix for c in 'rgb' for suffix in ['_mean','_std']]
    summary=[]
    for split in rows:
        for source in ['imdb_wiki','stargan','vqgan']:
            part=[r for r in data if r['split']==split and r['source']==source]
            entry=dict(split=split,source=source,n=len(part),
                dimensions=json.dumps(Counter(f"{r['width']}x{r['height']}" for r in part).most_common(8)),
                format_counts=json.dumps(Counter(r['format'] for r in part)),
                jpeg_sampling=json.dumps(Counter(str(r['jpeg_subsampling']) for r in part)),
                quantization_counts=json.dumps(Counter(r['quantization_signature'] for r in part).most_common(8)),
                n_quantization_tables=len(set(r['quantization_signature'] for r in part)))
            for field in numeric+pixelcols:
                a=np.array([r[field] for r in part]);entry[field+'_median']=float(np.median(a));entry[field+'_q05']=float(np.quantile(a,.05));entry[field+'_q95']=float(np.quantile(a,.95))
            summary.append(entry)
    write_csv(OUT/'image_summary.csv',summary)
    frame=pd.DataFrame(data)
    probs=probe(frame,rows,numeric+categorical,'header_only',categorical)+probe(frame,rows,pixelcols,'pixel_summary_only',[])
    write_csv(OUT/'shortcut_probe_metrics.csv',probs)
    print('Probe results:',json.dumps(probs),flush=True)
    duplicated=[]
    groups=defaultdict(list)
    for r in data:groups[r['decoded_sha256']].append(r)
    for group in groups.values():
        if len({r['split'] for r in group})>1:
            duplicated.append([dict(split=r['split'],image_id=r['image_id'],source=r['source']) for r in group])
    candidates=[]
    for a,b in [('train','val'),('train','test'),('val','test')]:
        first=[r for r in data if r['split']==a];second=[r for r in data if r['split']==b]
        right=np.array([int(r['phash64'],16) for r in second],dtype=np.uint64)
        for start in range(0,len(first),128):
            left=np.array([int(r['phash64'],16) for r in first[start:start+128]],dtype=np.uint64)
            distance=np.bitwise_count(left[:,None]^right[None,:])
            ii,jj=np.where(distance<=4)
            for i,j in zip(ii,jj):
                u=first[start+int(i)];v=second[int(j)]
                candidates.append(dict(split_a=a,split_b=b,source_a=u['source'],source_b=v['source'],
                    image_a=u['image_id'],image_b=v['image_id'],hamming=int(distance[i,j])))
    if candidates:write_csv(OUT/'perceptual_duplicate_candidates.csv',candidates)
    audit=dict(n_images=len(data),all_original_file_hashes_verified=True,cross_split_decoded_duplicate_groups=duplicated,
        n_perceptual_candidates=len(candidates),near_duplicates_are_not_confirmed=True,
        source_group_cross_split_verified_by_original_main_manifest=True)
    (OUT/'data_audit.json').write_text(json.dumps(audit,indent=2))
    print('Data audit complete:',json.dumps(audit),flush=True)


if __name__=='__main__':main()
