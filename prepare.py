from pathlib import Path
import cv2,numpy as np,random
cv2.setNumThreads(1)
def truth(p):
    a=[]
    for line in (p.parents[2]/'labels'/p.parent.name/(p.stem+'.txt')).read_text().splitlines():
        c,x,y,w,h=map(float,line.split())
        a.append([int(c),1280*(x-w/2),720*(y-h/2),1280*(x+w/2),720*(y+h/2)])
    return a

def patch(gray,x,y,side):
    side=max(16,round(side))
    l,t=round(x-side/2),round(y-side/2)
    a=cv2.getRectSubPix(gray,(side,side),(l+(side-1)/2,t+(side-1)/2))
    a=cv2.resize(a,(96,96),interpolation=cv2.INTER_LINEAR)
    lo,hi=np.percentile(a[::2,::2],[4,96])
    a=np.clip((a.astype('f')-lo)*(225/max(hi-lo,15))+12,0,255).astype('uint8')
    return a,l,t,side

def candidates(gray):
    H,W=gray.shape
    gray=cv2.GaussianBlur(gray,(3,3),.75)
    mid=np.median(gray[::12,::12])
    parts=[]
    for f in [.78,.94]:
        mask=cv2.threshold(gray,mid*f,255,cv2.THRESH_BINARY_INV)[1]
        for cnt in cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv2.boundingRect(cnt)
            k=max(w,h)
            if not (.019*H<k<.25*H and .19<w/h<1.65 and cv2.contourArea(cnt,oriented=True)<-.095*w*h):continue
            cx,cy=x+w/2,y+h/2
            b=gray[max(y-k//3,0):y+h+k//3,max(x-k//3,0):x+w+k//3]
            avg,std=cv2.meanStdDev(b); avg,std=avg.item(),std.item()
            if avg<.85*mid or std<.131*mid:continue
            if any(abs(cx-u)+abs(cy-v)<.23*k for score,u,v,z in parts):continue
            parts.append((std*avg,cx,cy,k))
    return sorted(parts,reverse=True)[:4]

if __name__=='__main__':
    rng=random.Random(105)
    for split in ['train','val','test']:
        P=Path('tiles')
        for kind in ['images','labels']:(P/kind/split).mkdir(exist_ok=True,parents=True)
        for i,p in enumerate(sorted(Path('dataset/images',split).glob('*.jpg'))):
            gray=cv2.imread(str(p))[:,:,1]
            for j,(c,l,t,r,b) in enumerate(truth(p)):
                size=max(r-l,b-t)
                x=(l+r)/2+rng.uniform(-.11,.11)*size
                y=(t+b)/2+rng.uniform(-.11,.11)*size
                tile,X,Y,S=patch(gray,x,y,size*rng.uniform(1.45,2.15))
                stem=p.stem+f'_{j}'
                cv2.imwrite(str(P/'images'/split/(stem+'.png')),tile)
                (P/'labels'/split/(stem+'.txt')).write_text(f'{c} {((l+r)/2-X)/S} {((t+b)/2-Y)/S} {(r-l)/S} {(b-t)/S}\n')
            if i%6==0:
                a=patch(gray,95,360,165)[0]
                cv2.imwrite(str(P/'images'/split/(p.stem+'_bg.png')),a)
                (P/'labels'/split/(p.stem+'_bg.txt')).write_text('')
        print(split,i+1,flush=True)
    for p in [Path('dataset'),Path('tiles')]:
        (p/'data.yaml').write_text(Path('data.yaml').read_text().replace('dataset/images/', 'images/'))




