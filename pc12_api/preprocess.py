import cv2
import numpy as np
from .segmentar_pc12 import segment

def square(crop, side):
    h, w = crop.shape[:2]
    scale = side / max(h, w)
    sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
    y, x = (side-sh)//2, (side-sw)//2
    image = np.zeros((side, side, 3), np.uint8)
    image[:] = (117, 112, 105)
    image[y:y+sh, x:x+sw] = cv2.resize(crop,(sw,sh),interpolation=cv2.INTER_AREA)
    return image, (y,x,sh,sw)

def segment_current(rgb):
    h,w=rgb.shape[:2]
    if max(h,w)>1440:
        rgb=cv2.resize(rgb,None,fx=1440/max(h,w),fy=1440/max(h,w),interpolation=cv2.INTER_AREA)
    s=segment(rgb)
    if s is not None and s.orientation_confident:return s,'estandar'
    alternate=segment(rgb,method='color',profile=True)
    if alternate is not None and alternate.orientation_confident:return alternate,'perfil'
    return None,'abstencion'

def pool(f):
    return np.r_[f.mean((1,2)),f.max((1,2))]

def classify_maps(f,coef,bias):
    c=len(f)
    channels=f.reshape(c,-1)
    avg=coef[:c]; peak=coef[c:]
    chosen=np.argmax(channels,axis=1)
    where=np.zeros_like(channels)
    where[np.arange(c),chosen]=peak*channels[np.arange(c),chosen]
    cam=(avg@channels/channels.shape[1]+where.sum(0)).reshape(f.shape[1:])
    gradcam=((avg+peak)@channels/channels.shape[1]).reshape(f.shape[1:])
    z=float(pool(f)@coef+bias)
    return float(1/(1+np.exp(-np.clip(z,-60,60)))),np.maximum(cam,0),np.maximum(gradcam,0)

def project(m,seg):
    crop=cv2.resize(m.astype(np.float32),seg.model_image.shape[1::-1])
    return cv2.warpAffine(crop,seg.inverse,seg.image.shape[1::-1])*seg.handle

def output(rgb,seg,heat,cutoff=None):
    clean=np.full_like(rgb,106)
    for zone in (seg.handle,seg.joint,seg.blade):
        clean[zone]=rgb[zone]
    zones=clean.copy()
    for mask,color in ((seg.handle,(36,220,204)),(seg.joint,(255,177,43)),(seg.blade,(112,150,255))):
        contours,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(zones,contours,-1,color,4)
    positive=heat[heat>0]
    boxes=[]
    overlay=rgb.copy()
    if positive.size and positive.max()>positive.min():
        lo=np.quantile(positive,.33)
        scaled=np.clip((heat-lo)/max(float(positive.max()-lo),1e-8),0,1)
        colors=cv2.cvtColor(cv2.applyColorMap(np.uint8(scaled*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
        alpha=(.55*scaled)[...,None]
        overlay=np.uint8(rgb*(1-alpha)+colors*alpha)
        binary=scaled>=max(.70,float(np.quantile(scaled[heat>0],.94)))
        if cutoff is not None:
            binary&=heat>=cutoff
        _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(binary))
        for x,y,w,h,a in sorted(stats[1:].tolist(),key=lambda r:r[-1],reverse=True)[:5]:
            if a>=max(36,seg.handle.sum()*.0004):
                boxes.append([x,y,w,h])
                cv2.rectangle(overlay,(x,y),(x+w-1,y+h-1),(2,251,223),5)
    return zones,overlay,boxes
