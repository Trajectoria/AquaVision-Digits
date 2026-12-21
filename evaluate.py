from infer import *
import csv,sys
R=Path('report')
R.mkdir(exist_ok=True)

def breakdown(rows,threshold):
    m=np.zeros((11,11),int)
    errors=[]
    for name,gt,ds in rows:
        remaining=list(gt)
        for d in ds:
            if d[-1]<threshold:continue
            g=max(remaining,key=lambda a:iou(d,a),default=None)
            if g and iou(d,g)>=.5:
                remaining.remove(g);m[g[0],d[0]]+=1
                if g[0]!=d[0]:errors.append([name,'wrong',g,d])
            else:
                m[10,d[0]]+=1;errors.append([name,'extra',None,d])
        for g in remaining:
            m[g[0],10]+=1;errors.append([name,'miss',g,None])
    tp=m[:10,:10].trace()
    p=tp/max(1,m[:,:10].sum());r=tp/max(1,m[:10].sum())
    return m,errors,dict(P=p,R=r,F1=2*p*r/max(1e-8,p+r))

def ap(rows):
    aps=[]
    for c in range(10):
        gt={n:[g for g in gs if g[0]==c] for n,gs,_ in rows}
        total=sum(map(len,gt.values()))
        ds=sorted([(n,d) for n,_,pred in rows for d in pred if d[0]==c],key=lambda a:-a[1][-1])
        vals=[]
        for thr in np.linspace(.5,.95,10):
            used=set();tp=[]
            for n,d in ds:
                match=max([(iou(d,g),i) for i,g in enumerate(gt[n]) if (n,i) not in used],default=(0,-1))
                if match[0]>=thr:used.add((n,match[1]))
                tp.append(match[0]>=thr)
            cum=np.cumsum(tp)
            rec=cum/max(1,total);prec=cum/np.arange(1,len(tp)+1)
            vals.append(np.mean([prec[rec>=k].max(initial=0) for k in np.linspace(0,1,101)]))
        aps.append(vals)
    return np.mean(aps,axis=0)[0],np.mean(aps)

def get_rows(split,net,scales):
    rows=[];times=[]
    for p in sorted(Path('dataset/images',split).glob('*.jpg')):
        a=cv2.imread(str(p))
        t=time.perf_counter()
        ds=net(a,scales=scales)
        times.append((time.perf_counter()-t)*1000)
        rows.append([p.name,truth(p),ds])
    return rows,np.mean(times),np.percentile(times,95)

def save(rows,split,conf):
    m,e,s=breakdown(rows,conf)
    np.savetxt(R/(split+'_matrix.csv'),m,fmt='%d',delimiter=',')
    (R/(split+'_errors.json')).write_text(json.dumps(e,indent=1))
    (R/(split+'_predictions.json')).write_text(json.dumps(rows))
    taken={}
    for name,kind,g,d in e:
        if taken.get(kind,0)>=3:continue
        taken[kind]=taken.get(kind,0)+1
        a=cv2.imread(str(Path('dataset/images',split,name)))
        if g:draw(a,[g],(80,187,255))
        if d:draw(a,[d])
        cv2.imwrite(str(R/(split+'_'+kind+'_'+name)),a)
    return s

def main(split):
    net=Detector()
    if split=='val':
        choices=[];cache={}
        for scales in [(4.3,),(4.9,),(4.,5.)]:
            rows,ms,p95=get_rows(split,net,scales)
            cache[scales]=rows
            a,b=ap(rows)
            for conf in [.2,.3,.35,.4,.45,.5,.65,.8]:
                m,e,s=breakdown(rows,conf)
                item=dict(scales=scales,conf=conf,**s,AP50=a,AP5095=b,ms=ms,p95=p95)
                choices.append(item);print(item,flush=True)
        winner=max(choices,key=lambda s:(s['F1'],s['P'],-s['ms'],s['conf']))
        (R/'comparison.json').write_text(json.dumps(choices,indent=2))
        cfg={k:winner[k] for k in ['conf','scales']}
        Path('selected.json').write_text(json.dumps(cfg))
        save(cache[cfg['scales']],split,cfg['conf'])
    elif split=='test':
        cfg=json.loads(Path('selected.json').read_text())
        rows,ms,p95=get_rows(split,net,cfg['scales'])
        s=save(rows,split,cfg['conf']);a,b=ap(rows)
        result=dict(**s,AP50=a,AP5095=b,ms=ms,p95=p95)
        print(result)
        (R/'test.json').write_text(json.dumps(result,indent=2))
    else:raise ValueError(split)
if __name__=='__main__':main(sys.argv[1])

