"""Extract frozen CLIP features only for uncached views and validate the 16 common probes."""
from core import *
from concurrent.futures import ThreadPoolExecutor
def image(r,b):
    data=(ROOT/r['relative_path']).read_bytes()
    assert sha(data)==r['sha256']
    with Image.open(io.BytesIO(data)) as im:
        assert (im.width,im.height,im.format)==(int(r['width']),int(r['height']),r['format'])
        x=im.convert('RGB')
    return x if b=='O' else unified(x)
@torch.inference_mode()
def main():
    t=gather()
    bmeta=json.loads((ROOT/'handoff/vqgan/run.json').read_text())
    assert bmeta['manifest_sha256']==digest(DATA/'shared_manifest.csv')
    assert bmeta['clip_sha256']==common.backbone_digest()
    assert bmeta['versions']['Pillow']==PIL.__version__ and bmeta['versions']['torch']==str(torch.__version__)
    for dep in [DATA/'probe16.py',W/'face_detection/common.py',W/'face_detection/clip_layers.py']:
        assert bmeta['code_sha256'][dep.relative_to(ROOT).as_posix()]==digest(dep)
    logs=[];start=time.monotonic()
    net,size=common.load_backbone(common.select_device('cuda'))
    assert size==224
    enc=IntermediateCLIP(net);pre=common.build_preprocess(224)
    def render(r,b,c):return pre(common.process(image(r,b),c))
    probes=read(DATA/'probe16_ids.csv')
    pixels={(r['view'],r['image_id']):r['rgb_sha256'] for r in read(DATA/'probe16_pixels.csv')}
    check=[]
    with np.load(DATA/'probe16_features.npz') as ref:
        assert ref['ids'].tolist()==[r['image_id'] for r in probes]
        for b in ['O','U']:
            ims=[image(r,b) for r in probes]
            assert all(sha(im.tobytes())==pixels[b,r['image_id']] for r,im in zip(probes,ims))
            x=torch.stack([pre(i) for i in ims]).cuda()
            raw,final=enc(x);torch.testing.assert_close(final,net.encode_image(x),rtol=.002,atol=.002)
            for key,features in [('final',final.cpu().numpy()),('layer19_raw',raw[:,18,:].cpu().numpy())]:
                delta=np.max(np.abs(features-ref[b+'_'+key]))
                assert delta<.001
                check.append(dict(view=b,branch=key,n=len(probes),pixel_hashes_matched=len(ims),max_absolute_error=float(delta)))
    save(HERE/'probe_replay.csv',check)
    print('Probe replay',check,flush=True)
    with ThreadPoolExecutor(5) as pool:
        for k,b,c in feature_jobs():
            if k=='celeba':
                waitfor(HERE/'lock.json')
                frozen=json.loads((HERE/'lock.json').read_text())
                assert frozen['manifest']==digest(DATA/'shared_manifest.csv') and frozen['calibration']==digest(HERE/'calibration.csv')
            rr=t[k];f=name(k,b,c);sig=signature(rr,b,c)
            # Only frozen features are shared. B's rows are selected by SHA-256, never by array position.
            sibling=ROOT/'tmp/vqgan_v2_20261217'/f.name
            ref=next(d for d in read(ROOT/'handoff/vqgan/extraction.csv') if (d['dataset'],d['base'],d['condition'])==(k,b,c))
            with np.load(sibling,allow_pickle=False) as cached:
                src=cached['sha256'].tolist();features=cached['features']
                assert cached['signature'].item()==ref['signature'] and len(src)==len(set(src))==len(rr)
                assert sha(features.tobytes())==ref['feature_sha256']
                assert features.shape==(len(src),1792) and features.dtype==np.float16
                index={h:i for i,h in enumerate(src)}
                common_rows=[i for i,r in enumerate(rr) if r['sha256'] in index]
                new_rows=[i for i,r in enumerate(rr) if r['sha256'] not in index]
                missing=[rr[i] for i in new_rows]
                assert len(missing)=={'base':1500,'other':1000}.get(k,0)
                assert all(r['source']==('stargan' if k=='base' else 'vqgan') for r in missing)
                reused=features[[index[rr[i]['sha256']] for i in common_rows]]
            if not f.exists():
                combined=np.empty((len(rr),1792),dtype=np.float16)
                combined[common_rows]=reused
                for a in range(0,len(missing),480):
                    part=missing[a:a+480];chunk=f.with_name(f.stem+f'_new_{a}.npz')
                    if not chunk.exists():
                        futures=[pool.submit(render,r,b,c) for r in part];res=[]
                        for j in range(0,len(part),24):
                            z=torch.stack([q.result() for q in futures[j:j+24]]).cuda()
                            layers,final=enc(z)
                            res.append(torch.cat((final,layers[:,18,:]),dim=1).half().cpu().numpy())
                        atom(chunk,features=np.vstack(res),signature=sig,sha256=hashes(part))
                    combined[new_rows[a:a+len(part)]]=fetch(chunk,sig,part)
                    print(k,b,c,a+len(part),'/',len(missing),'fresh; elapsed',round(time.monotonic()-start),flush=True)
                atom(f,features=combined,signature=sig,sha256=hashes(rr))
            arr=fetch(f,sig,rr)
            assert np.array_equal(arr[common_rows],reused)
            logs.append(dict(dataset=k,base=b,condition=c,rows=len(rr),reused=len(common_rows),fresh=len(missing),signature=sig,feature_sha256=sha(arr.tobytes()),B_feature_sha256=ref['feature_sha256']))
            save(HERE/'extraction.csv',logs)
    print('Complete',sum(r['rows'] for r in logs),flush=True)
if __name__=='__main__':main()

