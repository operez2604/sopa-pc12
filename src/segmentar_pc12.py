"""OpenCV segmentation and geometry for the PC12 PatchCore experiment."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Segmentation:
    image: np.ndarray
    handle: np.ndarray
    joint: np.ndarray
    blade: np.ndarray
    model_image: np.ndarray
    inverse: np.ndarray
    axis_degrees: float
    orientation_confident: bool


def candidates(rgb, profile=False):
    h,w=rgb.shape[:2]
    side=480
    sw,sh=round(w*side/max(h,w)),round(h*side/max(h,w))
    small=cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(cv2.GaussianBlur(small,(5,5),0),cv2.COLOR_RGB2LAB)
    light=lab[:,:,0]
    neutral=(abs(lab[:,:,1].astype(float)-128)<12)&(abs(lab[:,:,2].astype(float)-128)<16)
    for limit in (85,105,124):
        raw=np.uint8((light<limit)&neutral)*255
        clean=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
        clean=cv2.morphologyEx(clean,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(clean,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area=cv2.contourArea(contour)
            center,dimensions,_=cv2.minAreaRect(contour)
            length,thick=max(dimensions),min(dimensions)
            x,y,bw,bh=cv2.boundingRect(contour)
            minimum_area=.004 if profile else .012
            minimum_thickness=5 if profile else 11
            max_aspect=21 if profile else 10
            minimum_length=56 if profile else 77
            if not (minimum_area*sh*sw<area<.43*sh*sw and thick>minimum_thickness and minimum_length<length<418 and 1.55<length/thick<max_aspect):
                continue
            if x<=2 or y<=2 or x+bw>=sw-2 or y+bh>=sh-2:
                continue
            bx,by=center
            distance=((bx-sw/2)/(sw*.33))**2+((by-sh/2)/(sh*.38))**2
            mask=np.zeros(light.shape,np.uint8)
            cv2.drawContours(mask,[contour],-1,1,-1)
            inside=light[mask>0]
            quality=(area/(length*thick))**.7*(length/(1+distance))*max(.2,(150-float(np.median(inside)))/90)
            yield quality,mask,small


def seed(rgb, profile=False):
    best=max(candidates(rgb,profile),key=lambda c:c[0],default=None)
    return None if best is None else best[1]


def refine(rgb, initial):
    h,w=initial.shape
    small=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    core=cv2.erode(initial,np.ones((7,7),np.uint8))
    if not core.any():
        return initial
    near=cv2.dilate(initial,np.ones((17,17),np.uint8))
    labels=np.full((h,w),cv2.GC_BGD,np.uint8)
    labels[near>0]=cv2.GC_PR_BGD
    labels[initial>0]=cv2.GC_PR_FGD
    labels[core>0]=cv2.GC_FGD
    cv2.grabCut(small,labels,None,np.zeros((1,65)),np.zeros((1,65)),1,cv2.GC_INIT_WITH_MASK)
    cut=np.uint8((labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD))
    if .70<cut.sum()/initial.sum()<1.27:
        return cut
    return initial


def segment(rgb, method='grabcut', roi=None, profile=False):
    h,w=rgb.shape[:2]
    if roi is None:
        initial=seed(rgb,profile)
    else:
        x0,y0,x1,y1=roi
        initial=seed(rgb[y0:y1,x0:x1])
        if initial is not None:
            initial=cv2.resize(initial,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)
            placed=np.zeros((h,w),np.uint8)
            placed[y0:y1,x0:x1]=initial
            initial=cv2.resize(placed,(round(w*480/max(h,w)),round(h*480/max(h,w))),interpolation=cv2.INTER_NEAREST)
    if initial is None:
        return None
    components=refine(rgb,initial) if method=='grabcut' else initial
    mask=cv2.resize(components,(w,h),interpolation=cv2.INTER_NEAREST)
    py,px=np.nonzero(components)
    if len(px)<20:
        return None
    points=np.column_stack((px*w/components.shape[1],py*h/components.shape[0]))
    center=points.mean(axis=0)
    _,directions=np.linalg.eigh(np.cov(points.T))
    along=directions[:,-1]
    ortho=np.array([-along[1],along[0]])
    a,b=(points-center)@along,(points-center)@ortho
    left,right=np.quantile(a,[.005,.995])
    half=max(16,float(np.quantile(abs(b),.96)))
    length=float(right-left)
    yy,xx=np.ogrid[:h,:w]
    X,Y=xx-center[0],yy-center[1]
    a=X*along[0]+Y*along[1]
    b=X*ortho[0]+Y*ortho[1]
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    metallic=(lab[:,:,0]>139)&(abs(lab[:,:,1].astype(np.int16)-128)<12)&(abs(lab[:,:,2].astype(np.int16)-128)<15)
    corridor=abs(b)<half*.80
    distance=min(90,max(30,length*.11))
    l_side=(a>left-distance)&(a<left-7)&corridor
    r_side=(a<right+distance)&(a>right+7)&corridor
    l=float(metallic[l_side].mean()) if l_side.any() else 0
    r=float(metallic[r_side].mean()) if r_side.any() else 0
    confident=max(l,r)>.18 and abs(l-r)>.12
    if r>l:
        along=-along
        ortho=-ortho
        a,b=-a,-b
        left,right=-right,-left
    joint=(a>left-30)&(a<left+max(32,length*.08))&(abs(b)<half*1.18) if confident else np.zeros_like(mask,bool)
    blade=(a<=left-30)&(a>left-length*.7)&(abs(b)<half*1.32)&metallic if confident else np.zeros_like(mask,bool)
    # Only neutral metal similar to the end candidate is visualized. This is not a rust mask.
    blade=cv2.morphologyEx(blade.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)).astype(bool)
    joint=joint & ~blade
    # Keep a narrow band on both sides of the true edge. Remove distant background.
    rim=cv2.dilate(mask,np.ones((13,13),np.uint8)).astype(bool)
    model_source=np.full_like(rgb,117)
    model_source[rim]=rgb[rim]
    pad=max(22,length*.045)
    crop_w,crop_h=int(length+pad*2),int((half+pad)*2)
    matrix=np.array([[along[0],along[1],-center@along-left+pad],
                     [ortho[0],ortho[1],-center@ortho+half+pad]],dtype=np.float64)
    oriented=cv2.warpAffine(model_source,matrix,(crop_w,crop_h),flags=cv2.INTER_LINEAR,borderValue=(117,117,117))
    return Segmentation(rgb,mask.astype(bool),joint,blade,oriented,
                        cv2.invertAffineTransform(matrix),float(np.degrees(np.arctan2(along[1],along[0]))),confident)
