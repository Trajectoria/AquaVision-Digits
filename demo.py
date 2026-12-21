from evaluate import *
from collections import Counter
import subprocess
if __name__=='__main__':
    paths=sorted(Path('dataset/images/video').glob('*.jpg'))
    assert len(paths)==456
    src=encode('source.mp4',(1280,720),12)
    for p in paths:src.send(cv2.imread(str(p)).tobytes())
    src.close()
    subprocess.run([sys.executable,'infer.py','source.mp4','-o','complete.mp4','--stable'],check=True)
    pred=[json.loads(line) for line in Path('complete.mp4.jsonl').read_text().splitlines()]
    assert len(pred)==len(paths)
    rows=[[p.name,truth(p),ds] for p,ds in zip(paths,pred)]
    cfg=json.loads(Path('selected.json').read_text())
    results=save(rows,'video',cfg['conf'])
    print(results)
    counts=[]
    for g in range(3):
        m,_,_=breakdown(rows[152*g:152*(g+1)],cfg['conf'])
        counts.append(m.diagonal()[:10].tolist())
    print(counts)
    (R/'video.json').write_text(json.dumps(dict(**results,correct=counts)))
    cap=cv2.VideoCapture('complete.mp4');i=0;multi=False
    while True:
        ok,a=cap.read()
        if not ok:break
        if not multi and breakdown([rows[i]],cfg['conf'])[0][:10,:10].trace()>=2:
            cv2.imwrite(str(R/'multiple.jpg'),a);multi=True
        i+=1
    assert i==456 and multi
    cap.release()

