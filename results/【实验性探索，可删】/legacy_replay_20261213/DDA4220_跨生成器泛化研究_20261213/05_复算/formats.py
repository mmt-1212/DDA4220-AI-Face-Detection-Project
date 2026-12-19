"""File-level shortcut controls. No pixels or face images exported."""
from pathlib import Path
from collections import Counter
import os,csv,hashlib
from PIL import Image
B=Path(os.getenv('DDA_ROOT','D:/DDA4220'));O=Path(__file__).resolve().parent
P=next((B/'AI_Face_static_subset').rglob('sd.csv')).parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
m={r['image_id']:r['source'] for r in read(O/'small_ids.csv')}
counts=Counter();picked=Counter()
for name in ['sd','palette','commercial']:
    for r in read(P/(name+'.csv')):
        if r['Target']!='1':continue
        p=P/r['Image Path']
        sub=p.relative_to(P).parts[2] if name=='commercial' else name
        with Image.open(p) as im:key=(sub,im.format,im.width,im.height)
        counts[key]+=1
        if hashlib.sha256(p.read_bytes()).hexdigest() in m:picked[key]+=1
with (O/'format_counts.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['source','format','width','height','available','pilot'])
    for k,n in counts.most_common():w.writerow([*k,n,picked[k]])
print(counts.most_common(10),picked.most_common(10))
