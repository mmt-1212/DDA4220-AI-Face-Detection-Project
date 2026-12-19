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
    t=gather();logs=[];start=time.monotonic()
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
            if not f.exists():
                chunks=[]
                for a in range(0,len(rr),480):
                    part=rr[a:a+480];chunk=f.with_name(f.stem+f'_{a}.npz')
                    if not chunk.exists():
                        futures=[pool.submit(render,r,b,c) for r in part];res=[]
                        for j in range(0,len(part),24):
                            z=torch.stack([q.result() for q in futures[j:j+24]]).cuda()
                            layers,final=enc(z)
                            res.append(torch.cat((final,layers[:,18,:]),dim=1).half().cpu().numpy())
                        atom(chunk,features=np.vstack(res),signature=sig,sha256=hashes(part))
                    chunks.append(fetch(chunk,sig,part))
                    print(k,b,c,a+len(part),'/',len(rr),'elapsed',round(time.monotonic()-start),flush=True)
                atom(f,features=np.vstack(chunks),signature=sig,sha256=hashes(rr))
            arr=fetch(f,sig,rr)
            logs.append(dict(dataset=k,base=b,condition=c,rows=len(rr),signature=sig,feature_sha256=sha(arr.tobytes())))
            save(HERE/'extraction.csv',logs)
    print('Complete',sum(r['rows'] for r in logs),flush=True)
if __name__=='__main__':main()

