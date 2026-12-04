"""Class activation from the existing two-view logistic classifier."""
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from pc12_api.preprocess import output, segment_current
from vision import input_views

LABELS = {'Abolladura':'abolladura', 'Desfase':'desfase', 'Mal desbarbado':'mal_desbarbado'}


def project_views(maps, size, target):
    w,h=size
    tw,th=target
    side=224
    pw,ph=(side,round(side*h/w)) if w>=h else (round(side*w/h),side)
    px,py=round((side-pw)/2),round((side-ph)/2)
    full=cv2.resize(maps[0],(side,side))[py:py+ph,px:px+pw]
    full=cv2.resize(full,target)
    length=min(w,h)
    sx,sy=tw/w,th/h
    x0,y0=(w-length)/2,(h-length)/2
    # cv2 centers pixels at integer indices; PIL crop coordinates refer to edges.
    ax,ay=length*sx/side,length*sy/side
    matrix=np.float32([[ax,0,x0*sx+(ax-1)/2],[0,ay,y0*sy+(ay-1)/2]])
    center=cv2.warpAffine(cv2.resize(maps[1],(side,side)),matrix,target)
    return np.maximum(full+center,0)


@torch.inference_mode()
def predict(inspector,image,*,mask_piece=True):
    net=inspector.net
    x=input_views(image)
    features=net.maxpool(net.relu(net.bn1(net.conv1(x))))
    features=net.layer4(net.layer3(net.layer2(net.layer1(features)))).numpy()
    weights=inspector.W/inspector.scale
    maps=np.einsum('kvc,vchw->kvhw',weights.reshape(len(weights),2,512),features)
    logits=maps.mean(axis=(2,3)).sum(axis=1)+inspector.b-weights@inspector.mean
    probs=np.exp(logits-logits.max())
    winner=int(logits.argmax())
    category=inspector.config['classes'][winner]
    result=dict(verdict='OK' if category=='Buenos' else 'DEFECTO',confidence=float(probs[winner]/probs.sum()),
                mode='c',image_size=list(image.size),detections=[])
    if category=='Buenos':
        return result,category
    w,h=image.size
    ratio=min(1,1440/max(w,h))
    tw,th=max(1,round(w*ratio)),max(1,round(h*ratio))
    heat=project_views(maps[winner].astype(np.float32),(w,h),(tw,th))
    if not heat.max()>0:
        return result,category
    peak=float(heat.max())
    full_frame=np.ones((th,tw),bool)
    cutoff=None
    if mask_piece:
        # Keep the support threshold of the original map. Renormalizing only
        # within the piece could turn a weak residual response into a box.
        positive=heat[heat>0]
        low=float(np.quantile(positive,.33))
        if peak<=low:
            return result,category
        scaled=np.clip((positive-low)/(peak-low),0,1)
        cutoff=low+(peak-low)*max(.70,float(np.quantile(scaled,.94)))
        cv2.setRNGSeed(12)
        seg,_=segment_current(np.asarray(image))
        if seg is None:
            return result,category
        piece=seg.handle | seg.joint | seg.blade
        mask=cv2.resize(piece.astype(np.uint8),(tw,th),interpolation=cv2.INTER_NEAREST).astype(bool)
        heat=np.where(mask,heat,0)
        if heat.max()<cutoff:
            return result,category
    rgb=np.asarray(image.resize((tw,th)))
    blank=np.zeros_like(full_frame)
    _,_,boxes=output(rgb,SimpleNamespace(handle=full_frame,joint=blank,blade=blank),heat,cutoff)
    for x,y,bw,bh in boxes:
        left,top=int(x*w/tw),int(y*h/th)
        right,bottom=min(w,int(np.ceil((x+bw)*w/tw))),min(h,int(np.ceil((y+bh)*h/th)))
        result['detections'].append(dict(bbox=[left,top,right-left,bottom-top],
            score=float(heat[y:y+bh,x:x+bw].max()/peak),label=LABELS[category]))
    return result,category
