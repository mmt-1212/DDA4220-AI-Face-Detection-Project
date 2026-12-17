"""Supplemental Palette scores on the same calibration and already saved primary real scores."""
from score import *
from extract import image
from concurrent.futures import ThreadPoolExecutor
@torch.inference_mode()
def main():
    items=[r for r in read(ROOT/'output/cross_generator_followup_20261215/matched_manifest.csv') if r['source']=='palette']
    assert len(items)==500 and len(set(hashes(items)))==500
    assert not set(hashes(items)).intersection(hashes(read(DATA/'shared_manifest.csv')))
    rows=[dict(source='palette',image_id='palette_'+r['sha256'][:20],sha256=r['sha256'],label='1',relative_path='tmp/ablation_rerun/external_handoff/'+r['path'],
               format='JPEG',width=200,height=200,group_id='palette_'+r['sha256'],identity_status='unknown') for r in items]
    folder=HERE/'optional_palette';folder.mkdir(exist_ok=True)
    save(folder/'test_order.csv',rows)
    for r in rows:
        assert digest(ROOT/r['relative_path'])==r['sha256']
    print('500 Palette files verified',flush=True)
    waitfor(HERE/'evaluation.json')
    check_lock()
    real={}
    with gzip.open(HERE/'scores.csv.gz','rt',encoding='utf-8') as h:
        for r in csv.DictReader(h):
            if r['label']=='0':
                k=r['view'],r['experiment'],int(r['seed']),r['head'],r['source']
                real.setdefault(k,[]).append(float(r['score']))
    assert len(real)==216
    cal=calibration(HERE/'calibration.csv')
    real={k:np.array(r) for k,r in real.items()}
    original=ROOT/'handoff/vqgan'
    file=ROOT/'tmp/vqgan_v2_20261217/palette_U.npz'
    assert hashes(rows)==hashes(read(original/'optional_palette/test_order.csv'))
    # Validate the cache contract created by the B extraction code and the common image order.
    arg=['U','original','192center_BICUBIC_JPEG90_ss2',PIL.__version__,torch.__version__,common.backbone_digest(),24,
       digest(DATA/'probe16.py'),digest(W/'face_detection/common.py'),digest(W/'face_detection/clip_layers.py'),digest(original/'extract.py'),digest(original/'core.py'),orderhash(rows)]
    sig=sha((sha(json.dumps(arg).encode())+digest(original/'palette.py')).encode())
    features={'O':sd_or_palette(rows),'U':pair(fetch(file,sig,rows))}
    js(folder/'feature_check.json',dict(cache_signature=sig,file_digest=digest(file),image_order=orderhash(rows)))
    frames={(v,a,s):all_logits(load_models(a,s),features[v],cal[a,s,'fusion']) for v,a,s in product(['O','U'],ARMS,SEEDS)}
    metrics=emit(folder,cal,rows,frames,REALS,['palette'],real)
    assert len(metrics)==216
    print('Completed optional Palette',flush=True)
if __name__=='__main__':main()

