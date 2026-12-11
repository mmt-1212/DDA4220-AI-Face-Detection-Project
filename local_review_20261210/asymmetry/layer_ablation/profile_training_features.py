"""Describe layer magnitudes using training images only; no model/threshold fitting."""
import numpy as np
import run_ablation as run


def main():
    run.initialize()
    rows=run.common.read_rows(run.DATA,'train')
    source=np.array([r['source'] for r in rows])
    x=run.common.load_features(run.OUT,run.DATA,'train','original',True)
    length=[];contribution=[];pooled=[]
    for begin in range(0,len(x),512):
        batch=x[begin:begin+512].astype(np.float32)
        mean=batch.mean(1);middle=batch[:,11:22].mean(1)
        length.append(np.linalg.norm(batch,axis=-1))
        denominator=np.maximum(np.sum(mean**2,axis=-1),1e-12)
        contribution.append(np.einsum('nld,nd->nl',batch,mean)/(24*denominator[:,None]))
        pooled.append(np.stack([np.linalg.norm(mean,axis=1),np.linalg.norm(middle,axis=1)],axis=1))
    length=np.concatenate(length);contribution=np.concatenate(contribution);pooled=np.concatenate(pooled)
    assert np.allclose(contribution.sum(1),1,atol=1e-5)
    final=run.common.load_features(run.OLD,run.DATA,'train','original')
    poolnorm=np.column_stack([np.linalg.norm(final,axis=1),pooled])
    layer_rows=[];pool_rows=[];window_rows=[]
    for name in ['imdb_wiki','STARGAN','taming_transformer_VQGAN']:
        select=source==name
        for layer in range(24):
            layer_rows.append(dict(source=name,n=int(select.sum()),layer=layer+1,
                l2_norm_mean=float(length[select,layer].mean()),l2_norm_sd=float(length[select,layer].std(ddof=1)),
                contribution_to_all_mean_squared_norm=float(contribution[select,layer].mean())))
        for i,rep in enumerate(run.REPRESENTATIONS):
            pool_rows.append(dict(source=name,n=int(select.sum()),representation=rep,
                l2_norm_mean=float(poolnorm[select,i].mean()),l2_norm_sd=float(poolnorm[select,i].std(ddof=1))))
        for window,sl in [('early_01_11',slice(0,11)),('middle_12_22',slice(11,22)),('late_23_24',slice(22,24))]:
            window_rows.append(dict(source=name,window=window,
                contribution_to_all_mean_squared_norm=float(contribution[select,sl].sum(1).mean())))
    run.audit.write_csv(run.OUT/'training_layer_profile.csv',layer_rows)
    run.audit.write_csv(run.OUT/'training_pooled_profile.csv',pool_rows)
    run.audit.write_csv(run.OUT/'training_window_contributions.csv',window_rows)
    print(pool_rows)
    print(window_rows)


if __name__=='__main__':main()
