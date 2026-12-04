"""Review the ResNet decision head and compare spatial maps without fitting on test."""
import json
from collections import Counter
from time import perf_counter
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from vigente import FOLDS,MODELS,RES,OUT,SIDE,group,segment_current,stats
from experimentar import model_runner,square
from optimizar_patchcore import infer,load_rgb,output

FOLDS_FINAL={**FOLDS,'C':{'train':{'angular_bueno','angular_abolladura','metal_tardio'},
                         'cal':{'redondeada'},'test':{'metal_temprano'}}}

def feature(model,tensor,img):
    with torch.inference_mode():
        return model.feature_extractor(tensor(square(img,240)[0]).unsqueeze(0))['layer3'][0].numpy()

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

def maps_for(model,tensor,seg,coef,bias):
    f=feature(model,tensor,seg.model_image)
    p,cam,gcam=classify_maps(f,coef,bias)
    # Layer grid includes square padding. Remove it before projecting.
    _,(y,x,h,w)=square(seg.model_image,240)
    return p,project(cv2.resize(cam,(240,240))[y:y+h,x:x+w],seg),project(cv2.resize(gcam,(240,240))[y:y+h,x:x+w],seg)

def relative(map_):
    positive=map_[map_>0]
    return np.clip(map_/max(float(np.quantile(positive,.99)),1e-8),0,1) if len(positive) else map_

def fit(entries,cache,aug=None):
    weights=Counter((r['bloque'],r['etiqueta_equipo']=='OK') for r in entries)
    groups={v:sum(y==v for _,y in weights) for v in (False,True)}
    x=[];y=[];sw=[]
    for r in entries:
        label=r['etiqueta_equipo']!='OK'; values=[cache[r['id']]]
        if aug is not None:values.append(aug[r['id']])
        for v in values:
            x.append(v);y.append(label)
            sw.append(1/(len(values)*weights[r['bloque'],not label]*groups[not label]))
    sw=np.array(sw)*len(y)/sum(sw)
    norm=StandardScaler().fit(x,sample_weight=sw)
    reg=LogisticRegression(C=.15,max_iter=500,random_state=12).fit(norm.transform(x),y,sample_weight=sw)
    coef=reg.coef_[0]/norm.scale_
    return coef,float(reg.intercept_[0]-norm.mean_@coef)

def measure(rows,key):
    m=stats([r for r in rows if key in r],key)
    if m['n']:
        (tn,fp),(fn,tp)=m['matriz']
        m['especificidad']=tn/(tn+fp) if tn+fp else None
        if not m['ambas_clases']:
            for k in ('accuracy','precision','f1'):m[k]=None
    return m

def run():
    cv2.setNumThreads(2)
    source=json.loads((OUT/'grupos.json').read_text(encoding='utf-8'))
    unique={}
    for r in source:
        if r['etiqueta_equipo'] and '|' not in r['etiquetas_toma']:
            unique.setdefault(r['toma'],dict(r,bloque=group(r)))
    rows=list(unique.values())
    model,tensor,predict=model_runner('patchcore');model.eval()
    banks={k:torch.load(MODELS/v,weights_only=True)['bank'] for k,v in json.loads((MODELS/'bancos.json').read_text()).items()}
    cache={}; aug={}; status={}; art=RES/'modo_b'
    art.mkdir(parents=True,exist_ok=True)
    for r in rows:
        start=perf_counter();seg,_=segment_current(load_rgb(OUT/r['foto']))
        status[r['id']]=round(1000*(perf_counter()-start),2)
        if seg is None:continue
        img=seg.model_image
        cache[r['id']]=pool(feature(model,tensor,img))
        if any(r['bloque'] in v['train'] for v in FOLDS_FINAL.values()):
            # Applied only when fitting the fold. Small exposure perturbation, no geometric edits.
            altered=np.uint8(np.clip((img.astype(np.float32)-117)*.92+117,0,255))
            aug[r['id']]=pool(feature(model,tensor,altered))
    print('segmentación',len(cache),len(rows),flush=True)
    measurements={}; results=[]
    for fold,roles in FOLDS_FINAL.items():
        assert len(set().union(*roles.values()))==sum(map(len,roles.values()))
        train=[r for r in rows if r['bloque'] in roles['train'] and r['id'] in cache and r['vista'] not in ('ocluida','perfil_en_mano')]
        test=[r for r in rows if r['bloque'] in roles['test'] and (fold!='C' or (r['vista']=='cara' and r['diseno']=='metal'))]
        assert not {r['toma'] for r in train}&{r['toma'] for r in test}
        co,bi=fit(train,cache); ca,ba=fit(train,cache,aug)
        if fold=='A':np.savez(MODELS/'modo_b.npz',coef=co,offset=bi)
        block=[]
        for r in test:
            i=r['id']
            row=dict(id=i,archivo=r['archivo_interno'],etiqueta=r['etiqueta_equipo'],fold=fold,
                     bloque=r['bloque'],vista=r['vista'],diseno=r['diseno'],pre_ms=status[i])
            block.append(row)
            if i not in cache:continue
            v=cache[i]
            p=float(1/(1+np.exp(-np.clip(v@ca+ba,-60,60))))
            row['aumento']='DEFECTO' if p>=.5 else 'OK'
            seg,_=segment_current(load_rgb(OUT/r['foto']))
            if seg is None:
                row.pop('aumento');continue
            start=perf_counter()
            p,cam,grad=maps_for(model,tensor,seg,co,bi)
            row.update(resnet='DEFECTO' if p>=.5 else 'OK',score=p,res_ms=(perf_counter()-start)*1000)
            key=r['diseno']+'/'+r['vista']
            # Only banks fitted on normals within this exact fold and design are eligible.
            eligible=fold=='A' and key in banks
            variants={'gradcam':grad,'cam':cam}
            if eligible and row['resnet']=='DEFECTO':
                model.memory_bank=banks[key]
                start=perf_counter()
                _,patch=infer(predict,seg,SIDE)
                variants.update(patchcore=patch,fusion=(relative(grad)+relative(patch))/2)
                row['patch_ms']=(perf_counter()-start)*1000
            for name,heat in variants.items():
                _,over,boxes=output(seg.image,seg,heat,None if row['resnet']=='DEFECTO' else float('inf'))
                photo=Image.fromarray(over);photo.thumbnail((590,440))
                path=art/f'{fold}_{i}_{name}.jpg';photo.save(path,quality=85)
                row[name+'_mapa']=path.relative_to(RES.parent).as_posix()
                row[name+'_cajas']=boxes
            if 'fusion' in variants:
                left=variants['gradcam']; right=variants['patchcore']
                if left.max()>0 and right.max()>0:
                    a=relative(left)>=.7;b=relative(right)>=.7
                    row['iou_respuesta']=float((a&b).sum()/max(1,(a|b).sum()))
        results.extend(block)
        measurements[fold]={'resnet':measure(block,'resnet'),'aumento':measure(block,'aumento'),
                            'reservadas':len(test),'entrenamiento':dict(Counter(r['etiqueta_equipo'] for r in train))}
        print(fold,measurements[fold],flush=True)
    (RES/'modo_b.json').write_text(json.dumps({'cobertura':[len(cache),len(rows)],'reservas':measurements,'fotos':results},ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':run()
