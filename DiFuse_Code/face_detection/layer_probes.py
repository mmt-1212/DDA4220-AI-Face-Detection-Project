"""Exploratory layer probes using the original and JPEG80 feature caches."""
import argparse
from collections import defaultdict

import numpy as np
from sklearn.linear_model import Ridge

from . import common
from .metrics import write_csv, binary_metrics

DATA = common.DATA_ROOT
CONDITIONS = ["original", "jpeg80"]
SOURCES = ['imdb_wiki', 'STARGAN', 'taming_transformer_VQGAN']
NAMES={'imdb_wiki':'real','STARGAN':'stargan','taming_transformer_VQGAN':'vqgan'}


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def prepare():
    selected=[]
    for split,count in [('train',96),('val',48),('test',96)]:
        rows=common.read_rows(DATA,split)
        for source in SOURCES:
            group=defaultdict(list)
            for i,r in enumerate(rows):
                if r['source']==source:
                    group[r.get('source_group_id') or r['sha256']].append((i,r))
            rng=np.random.default_rng(20261210)
            keys=sorted(group)
            keys=[keys[int(i)] for i in rng.permutation(len(keys))[:count]]
            for key in keys:
                candidates=sorted(group[key],key=lambda pair:pair[1]['sha256'])
                index,row=candidates[int(rng.integers(len(candidates)))]
                selected.append(dict(split=split,manifest_index=index,**row))
    assert len(selected)==720
    return selected


def load_features(rows, condition, multi):
    parts = []
    for split in ("train", "val", "test"):
        indices = [r["manifest_index"] for r in rows if r["split"] == split]
        x = common.load_features(common.OUT_ROOT, DATA, split, condition, multi)
        parts.append(x[indices].astype(np.float32))
    return np.concatenate(parts)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = prepare()
    split = np.array([r["split"] for r in rows])
    source = np.array([NAMES[r["source"]] for r in rows])
    results, geometry = [], []
    for condition in CONDITIONS:
        layers = load_features(rows, condition, True)
        final = load_features(rows, condition, False)
        representations=[(f'layer_{i+1:02d}',layers[:,i,:]) for i in range(24)]
        representations += [('layer_mean',layers.mean(1)),('final_768',final)]
        for name,raw in representations:
            z=unit(raw)
            centers={n:z[(split=='train')&(source==n)].mean(0) for n in ['real','stargan','vqgan']}
            ds=centers['stargan']-centers['real'];dv=centers['vqgan']-centers['real']
            geometry.append(dict(condition=condition,representation=name,
                cosine_star_real_vs_vq_real=float(unit(ds)@unit(dv)),
                star_real_center_distance=float(np.linalg.norm(ds)),vq_real_center_distance=float(np.linalg.norm(dv))))
            for task in ['stargan','vqgan']:
                tr=(split=='train')&((source=='real')|(source==task))
                va=(split=='val')&((source=='real')|(source==task))
                ytrain=(source[tr]==task).astype(float)
                yval=(source[va]==task).astype(int)
                for alpha in [.1,1.,10.]:
                    model=Ridge(alpha=alpha,fit_intercept=True,solver='cholesky')
                    model.fit(z[tr],ytrain)
                    cutoff,_,_,_=common.best_threshold(yval,model.predict(z[va]))
                    for target in ['stargan','vqgan']:
                        te=(split=='test')&((source=='real')|(source==target))
                        y=(source[te]==target).astype(int)
                        metrics=binary_metrics(y,model.predict(z[te]),cutoff)
                        results.append(dict(train_condition=condition,test_condition=condition,task=task,test_fake=target,
                            relation='seen' if target==task else 'unseen',representation=name,alpha=alpha,threshold=cutoff,**metrics))

    out = common.WORKSPACE / "outputs/probes"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "layer_probe_metrics.csv", results)
    write_csv(out / "layer_geometry.csv", geometry)


if __name__ == "__main__":
    main()
