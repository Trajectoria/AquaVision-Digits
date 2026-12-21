import os
os.environ['YOLO_OFFLINE']='true'
os.environ['OMP_NUM_THREADS']='4'
import torch
from ultralytics import YOLO
from pathlib import Path
if __name__=='__main__':
    torch.set_num_threads(4)
    model=YOLO('tiny.yaml')
    model.train(data=str(Path('tiles/data.yaml').resolve()),epochs=55,batch=32,imgsz=96,
        device='cpu',workers=0,cache='ram',project=str(Path('runs').resolve()),name='cards',
        pretrained=False,amp=False,seed=73,optimizer='AdamW',lr0=.003,lrf=.05,cos_lr=True,
        warmup_epochs=2,mosaic=0,fliplr=0,flipud=0,scale=.13,translate=.06,degrees=11,
        hsv_h=0,hsv_s=0,hsv_v=.18,patience=16,plots=True,save=True)
