from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np,csv,zipfile,io
O=Path(__file__).resolve().parent
cur=np.load(O/'curves.npz')
im=Image.new('RGB',(1940,1270),'#f2f6fa');d=ImageDraw.Draw(im)
def t(x,y,s,size=24,col='#19324b',bold=False,anchor='lm'):
    f=ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size)
    d.text((x,y),s,font=f,fill=col,anchor=anchor)
t(52,54,'Layer 19   /   Cross-generator ranking at low false-positive rates',41,bold=True)
t(54,108,'ROC and PR averaged over eight views per seed. Published UnivFD uses a single head. The two Layer 19 checkpoints are shown separately.',23)
colors=['#8570b1','#d58325','#06776d']
for k,title in enumerate(['Published UnivFD  /  no local training','Layer 19  /  validation-selected','Layer 19  /  epoch 100']):
    x=55+640*k;d.line((x,167,x+45,167),colors[k],7);t(x+58,167,title,24,bold=True)
for a,task in enumerate(['stargan','vqgan']):
    y=232+465*a
    t(55,y,['Test on VQGAN     /     Layer 19 trained on StarGAN','Test on StarGAN     /     Layer 19 trained on VQGAN'][a],28,bold=True)
    for j,title in enumerate(['ROC   /   TPR vs FPR','Low-FPR ROC   /   TPR vs FPR','PR   /   Precision vs recall']):
        x=48+j*630;d.rounded_rectangle((x,y+29,x+590,y+420),15,'white');t(x+23,y+63,title,23,bold=True)
        X=x+76;Y=y+370;w=480;hh=267;last=50 if j==1 else 1000
        for z in range(6):
            u=X+w*z/5;v=Y-hh*z/5
            d.line((u,Y-hh,u,Y),'#dce4ef',2);d.line((X,v,X+w,v),'#dce4ef',2)
            t(u,Y+25,str(z if j==1 else 20*z)+'%',18,anchor='mm');t(X-9,v,str(20*z)+'%',18,anchor='rm')
        if j==2:d.line((X,Y-hh/3,X+w,Y-hh/3),'#8591a1',2)
        if j==0:d.line((X,Y,X+w,Y-hh),'#8591a1',2)
        for k,m in enumerate(['UnivFD','val_selected','epoch100']):
            b=cur[task+'_'+m+'_macro'][int(j==2)]
            d.line([(X+w*i/last,Y-hh*b[i]) for i in range(last+1)],colors[k],5)
            if j==1:
                u=X+w*.2;v=Y-hh*b[10]
                d.ellipse((u-6,v-6,u+6,v+6),colors[k])
                t(X+w-12,Y-22-29*k if a==1 else Y-119-29*k,f'{100*b[10]:.2f}%',21,colors[k],True,'rm')
t(55,1179,'Dots and labels show TPR at test FPR ≤ 1% per view. They are diagnostic values, not validation-calibrated deployment results.',23,bold=True)
t(55,1223,'Each view contains 2,000 real and 1,000 fake images. PR shows the interpolated precision envelope. Random precision is 1/3.',22)
im.save(O/'P0_ROC_PR.png');im.thumbnail((820,580));im.save(O/'preview.png')
