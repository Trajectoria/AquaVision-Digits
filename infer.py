"""Full-frame detector and video runner. No labels or simulator at inference."""
import os
os.environ['YOLO_OFFLINE']='true'
import argparse, time, json
from prepare import *
import torch
from ultralytics import YOLO
import imageio_ffmpeg as ff
torch.set_num_threads(3)

def iou(a,b):
    x,y,r,s=a[1:5];u,v,w,h=b[1:5]
    inter=max(0,min(r,w)-max(x,u))*max(0,min(s,h)-max(y,v))
    return inter/max(1,(r-x)*(s-y)+(w-u)*(h-v)-inter)

class Detector:
    def __init__(self,model='best.pt'):
        self.net=YOLO(model).model.float().eval().fuse(verbose=False)
        self(np.zeros((240,320,3),np.uint8),warm=True)
    @torch.inference_mode()
    def __call__(self,frame,conf=.005,scales=(4.35,),warm=False):
        H,W=frame.shape[:2]
        gray=cv2.extractChannel(frame,1)
        cs=candidates(gray) if not warm else [(1,80,80,30)]*3
        if not cs:return []
        tiles=[patch(gray,x,y,k*f) for _,x,y,k in cs for f in scales]
        tensor=torch.from_numpy(np.stack([a[0] for a in tiles])).float()[:,None].repeat(1,3,1,1)/255
        pred=self.net(tensor)[0].transpose(1,2).numpy()
        boxes=[]
        for (_,l,t,s),ps in zip(tiles,pred):
            best=ps[:,4:].max(1).argmax()
            row=ps[best]
            c=int(row[4:].argmax()); prob=float(row[4+c])
            if prob<conf:continue
            x,y,w,h=map(float,row[:4]*(s/96))
            if abs(x-s/2)+abs(y-s/2)>.25*s:continue
            red=frame[max(0,int(t+y-h/2)):int(t+y+h/2),max(0,int(l+x-w/2)):int(l+x+w/2),2]
            if not red.size:continue
            low,high=np.percentile(red,[7,85])
            if low>.69*high:continue
            boxes.append([c,max(0,l+x-w/2),max(0,t+y-h/2),min(W,l+x+w/2),min(H,t+y+h/2),prob])
        keep=[]
        for b in sorted(boxes,key=lambda z:-z[-1]):
            cx=(b[1]+b[3])/2
            cy=(b[2]+b[4])/2
            if max(b[3]-b[1],b[4]-b[2])<.05*H:continue
            if all(iou(b,a)<.4 and not (a[1]<cx<a[3] and a[2]<cy<a[4]) for a in keep):keep.append(b)
        return keep

def draw(frame,boxes,color=(90,255,183)):
    for c,l,t,r,b,*score in boxes:
        x,y,u,v=map(round,(l,t,r,b))
        label=f'{c}   {score[0]:.2f}' if score else f'GT {c}'
        cv2.rectangle(frame,(x,y),(u,v),color,2,cv2.LINE_AA)
        y=y-5 if y>=30 else min(frame.shape[0]-3,v+25)
        x=max(0,min(frame.shape[1]-100,x))
        cv2.rectangle(frame,(x,y-23),(x+99,y+1),color,-1)
        cv2.putText(frame,label,(x+5,y-5),cv2.FONT_HERSHEY_SIMPLEX,.65,(29,37,26),2,cv2.LINE_AA)
    return frame

def encode(path,size,fps):
    out=ff.write_frames(str(path),size,pix_fmt_in='bgr24',fps=fps,codec='libx264',output_params=['-crf','17','-preset','veryfast','-movflags','+faststart'],quality=None,macro_block_size=1)
    out.send(None)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',help='video path or camera index')
    ap.add_argument('-o',default='result.mp4')
    ap.add_argument('--show',action='store_true')
    ap.add_argument('--conf',type=float)
    ap.add_argument('--stable',action='store_true')
    from stable import History
    hist=History()
    args=ap.parse_args()
    cfg=json.loads(Path('selected.json').read_text())
    if args.conf is not None:cfg['conf']=args.conf
    detector=Detector()
    cap=cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():raise SystemExit('Cannot open input')
    out=None
    n=0;seen=set();start=time.perf_counter()
    try:
        with open(str(args.o)+'.jsonl','w') as log:
            while True:
                ok,frame=cap.read()
                if not ok:break
                if out is None:out=encode(args.o,frame.shape[1::-1],cap.get(cv2.CAP_PROP_FPS) or 25)
                boxes=detector(frame,**cfg)
                if args.stable:boxes=hist.update(boxes)
                log.write(json.dumps(boxes)+'\n')
                seen.update(b[0] for b in boxes)
                draw(frame,boxes)
                out.send(frame.tobytes());n+=1
                if args.show:
                    cv2.imshow('AquaVision | Q to stop',frame)
                    if cv2.waitKey(1)&255 in [27,113]:break
    finally:
        cap.release()
        if out:out.close()
        if args.show:cv2.destroyAllWindows()
    print(n,'frames, FPS',round(n/(time.perf_counter()-start),2),'detected',sorted(seen),'absent',sorted(set(range(10))-seen))
    if not n:raise SystemExit('No frames')



