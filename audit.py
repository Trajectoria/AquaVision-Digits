from prepare import *
import hashlib,json,csv
from collections import Counter
from pathlib import Path
from matplotlib import pyplot as plt
R=Path('report'); R.mkdir(exist_ok=True)
seen=set();groups=set(); crops={}
with (R/'counts.csv').open('w',newline='') as f:
    out=csv.writer(f);out.writerow(['split','images','multi','digit','images_with_digit','boxes'])
    for split in ['train','val','test','video']:
        hist=Counter();im=Counter();multi=0;batch=set()
        files=sorted(Path('dataset/images',split).glob('*.jpg'))
        for p in files:
            batch.add(p.name[:3])
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            assert h not in seen
            seen.add(h)
            gt=truth(p)
            meta=json.loads((Path('dataset/meta',split)/(p.stem+'.json')).read_text())
            keep=[b for b in meta['boxes'] if b[-1]>=.65]
            assert len(keep)==len(gt)
            assert len({a[0] for a in gt})==len(gt)
            if len(gt)>1:multi+=1
            for (c,l,t,r,b),raw in zip(gt,keep):
                assert c==raw[0] and 0<=c<=9 and -.001<=l<r<=1280.001 and -.001<=t<b<=720.001
                assert np.allclose([l,t,r,b],np.clip(raw[1:5],0,[1280,720,1280,720]),atol=.001)
                if split=='train' and c not in crops and t>40 and b<680 and r-l>=84:
                    a=cv2.imread(str(p))
                    x,y=round((l+r)/2),round((t+b)/2); k=round(max(r-l,b-t)*.85)
                    cv2.rectangle(a,(round(l),round(t)),(round(r),round(b)),(50,245,180),2)
                    a=cv2.getRectSubPix(a,(2*k,2*k),(x,y))
                    a=cv2.resize(a,(208,208));cv2.putText(a,str(c),(9,28),0,.85,(255,255,255),2)
                    crops[c]=a
            hist.update(a[0] for a in gt);im.update(set(a[0] for a in gt))
        assert batch.isdisjoint(groups);groups.update(batch)
        print(split,len(files),sum(hist.values()),multi,sorted(hist.items()))
        for c in range(10):out.writerow([split,len(files),multi,c,im[c],hist[c]])
print('Unique frames',len(seen),'groups',len(groups))
cv2.imwrite(str(R/'annotations.jpg'),np.vstack([np.hstack([crops[j] for j in range(i,i+5)]) for i in (0,5)]))
m=np.loadtxt(R/'test_matrix.csv',delimiter=',',dtype=int)
fig,ax=plt.subplots(figsize=(7,6))
ax.imshow(m,cmap='Blues')
for i,j in np.ndindex(m.shape):
    if m[i,j]:ax.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>=8 else '#102445')
for setter in [ax.set_xticks,ax.set_yticks]:setter(range(11),[*range(10),'BG'])
ax.set(xlabel='Predicted',ylabel='Ground truth',title='Independent test  /  100 frames')
fig.tight_layout();fig.savefig(R/'test_matrix.png',dpi=155)
