import numpy as np,zipfile,csv,sys,hashlib
from pathlib import Path
base=Path(__file__).resolve().parents[2]/'appendix'
r=base/'cross_domain_v2_20261217/replay'
e=base/'unseen_generator_test_features_20261218'
out=Path(__file__).resolve().parent
fc=Path(sys.argv[1])
assert hashlib.sha256(fc.read_bytes()).hexdigest()=='477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847'
with zipfile.ZipFile(fc) as z:w,b=[np.frombuffer(z.read('fc_weights/data/'+str(i)),dtype='<f4') for i in range(2)]
def rows(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def score(f,rs):
 with np.load(f) as a:
  assert list(a['image_id'].astype(str))==[i['image_id'] for i in rs]
  return a['final_raw'].astype('f')@w+b
val=rows(r/'indices/val.csv')
cut=max(np.sort(score(r/f'features/val_{v}.npz',val)[[a['source']=='imdb' for a in val]])[-11] for v in ['original','jpeg80','resize50'])
old=set((out/'old_hashes.txt').read_text().split())
test=rows(r/'indices/test.csv');ext=rows(e/'test_index.csv')
s=np.array([i['source'] for i in test+ext])
keep=np.array([i['sha256'] not in old for i in test+ext])
assert sum(~keep)==265
with (out/'UnivFD.csv').open('w',newline='') as f:
 writer=csv.writer(f);writer.writerow('view real fake n AUC FPR_default TPR_default FPR_cal TPR_cal'.split())
 for v in 'OU':
  a=np.r_[score(r/f'features/test_{v}.npz',test),score(e/f'test_{v}.npz',ext)]
  for real in ['imdb','ffhq','celeba']:
   x=np.sort(a[s==real])
   for fake in ['sd15','palette','stylegan3','flux1_dev','flux1_pro','sdxl','stargan','vqgan']:
    y=a[(s==fake)&keep]
    auc=(x.searchsorted(y)+x.searchsorted(y,'right')).mean()/2/len(x)
    line=[v,real,fake,len(y),*np.round(100*np.array([auc,(x>=0).mean(),(y>=0).mean(),(x>cut).mean(),(y>cut).mean()]),4)]
    writer.writerow(line)
    if real=='celeba' or real=='imdb' and v=='O' and fake=='vqgan':print(*line)

