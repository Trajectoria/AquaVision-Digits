"""Capture the course simulator at controlled poses. Run from repository root."""
from pathlib import Path
import base64,random,math,json,hashlib,urllib.request
from playwright.sync_api import sync_playwright
P=Path('dataset')
web=Path('site')
url='https://green-leaf-55cb.ovo-wxy07.workers.dev/'
files=['site.html','world.js','props.js','rov.js','water.js','app.js','style.css','build/three.min.js']
for f in files:
    p=web/f
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve(url+('' if f=='site.html' else f),p)
P.mkdir(exist_ok=True)
(P/'source.json').write_text(json.dumps(dict(url=url,sha256={f:hashlib.sha256((web/f).read_bytes()).hexdigest() for f in files}),indent=2))
render="""([x,y,z,a,b,t])=>{
 body.position.set(x,y,z);heading=a;pitch=b;draw(1000*t);
 let boxes=[];
 cards.forEach((c,i)=>{
   let ps=[-1,1].flatMap(u=>[-1,1].map(v=>new V(u*.056,.0021,v*.0475).applyMatrix4(c.matrixWorld).project(eye)));
   if(ps.some(p=>p.z>1||p.z< -1))return;
   let xx=ps.map(p=>640*(1+p.x)),yy=ps.map(p=>360*(1-p.y));
   let l=min(...xx),r=max(...xx),s=min(...yy),d=max(...yy);
   let vis=max(0,min(1280,r)-max(0,l))*max(0,min(720,d)-max(0,s))/((r-l)*(d-s));
   if(vis>0) boxes.push([order[i],l,s,r,d,vis]);
 });
 return [cam.toDataURL('image/jpeg',.94).split(',')[1],boxes]
}"""
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader','--allow-file-access-from-files'])
    page=browser.new_page()
    page.on('pageerror',lambda e:print(e))
    page.add_init_script("window.requestAnimationFrame=()=>1;")
    page.goto((web/'site.html').resolve().as_uri())
    for g in range(19):
        split='train' if g<12 else 'val' if g<14 else 'test' if g<16 else 'video'
        rng=random.Random(2300+g)
        seq=rng.sample(range(10),10)
        water=['training','clear','overcast','green'][g%4] if g<12 else ['training','green','clear','overcast','training','clear','green'][g-12]
        page.evaluate("""([s,o,w])=>{Math.random=()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296);order=o;setDigits(o);water.value=w;updateConditions()}""",[2300+g,seq,water])
        for kind in ['images','labels','meta']:(P/kind/split).mkdir(parents=True,exist_ok=True)
        n=40 if g<12 else 50 if g<16 else 152
        for i in range(n):
            name=f'g{g:02}_{i:03}'
            file=P/'images'/split/(name+'.jpg')
            if file.exists(): continue
            if split=='video':
                t=i/12
                y=[.77,1.02,1.53][g-16]+.066*math.sin(t*1.5)
                z=4.93-7.91*i/(n-1)
                x=-3.46+.088*math.sin(t*1.17+g)
                a=.17*math.cos(t*.93+g); b=.03*math.sin(t)
            else:
                t=g*22+i*.31
                y=rng.uniform(.59,1.34) if i%4!=3 else rng.uniform(1.34,2.06)
                a=rng.uniform(-.51,.51); b=rng.uniform(-.15,.15)
                x=-3.46+rng.uniform(-.39,.39)*(y-.23)
                z=4.8-i%10*7.6/9+rng.uniform(-.27,.27)*(y-.23)-y*b
            pose=[x,y,z,a,b,t]
            data,boxes=page.evaluate(render,pose)
            labels=[]
            for c,l,u,r,d,v in boxes:
                if v<.65:continue
                l,u,r,d=max(0,l),max(0,u),min(1280,r),min(720,d)
                labels.append(f'{c} {(l+r)/2560:.7f} {(u+d)/1440:.7f} {(r-l)/1280:.7f} {(d-u)/720:.7f}\n')
            (P/'labels'/split/(name+'.txt')).write_text(''.join(labels))
            (P/'meta'/split/(name+'.json')).write_text(json.dumps(dict(group=g,water=water,order=seq,pose=pose,boxes=boxes)))
            file.write_bytes(base64.b64decode(data))
            if i%20==0:print(name,labels,flush=True)
    browser.close()
