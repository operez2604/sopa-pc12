import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image,ImageOps

from auditar_patchcore import DATA,HOLDOUT,OUT
from experimentar import model_runner,name,square
from segmentar_pc12 import segment

CONFIGS=((240,.10),(384,.02),(384,.10))
DEFAULT=(384,.02)


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))


def infer(predict,seg,side):
    image,(y,x,h,w)=square(seg.model_image,side)
    with torch.inference_mode():
        _,heat=predict(image)
    heat=cv2.resize(np.squeeze(heat).astype(np.float32),(side,side))
    cropped=cv2.resize(heat[y:y+h,x:x+w],seg.model_image.shape[1::-1])
    original=cv2.warpAffine(cropped,seg.inverse,seg.image.shape[1::-1])
    scope=cv2.dilate(np.uint8(seg.handle),np.ones((13,13),np.uint8)).astype(bool)
    return float(np.quantile(original[scope],.997)),np.where(scope,original,0)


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


def assemble(records, review):
    if review is None:
        files=[r['archivo'] for r in records.values() if r['vista_banco_propuesta']]
        return {'lisa_angular/cara':(files,[])},dict.fromkeys(map(name,HOLDOUT),'UNKNOWN')
    with review.open(encoding='utf-8-sig',newline='') as stream:
        assigned=[r for r in csv.DictReader(stream) if r['split']]
    identities={}; buckets={}; seen=set(); test={}
    for r in assigned:
        file,piece,part=r['archivo'],r['pieza'].strip().casefold(),r['split']
        if file in seen or file not in records or not piece or part not in ('train','cal','test'):
            raise ValueError('Cada foto asignada requiere un nombre único, ID y partición válida.')
        seen.add(file)
        if identities.setdefault(piece,part)!=part:
            raise ValueError(f'La pieza {piece} aparece en más de una partición.')
        if part=='test':
            test[file]=r['qa']
            continue
        meta=records[file]
        if r['qa']=='OK' and meta['segmento_generado'] and meta['orientacion_confiable'] and meta['vista']!='ocluida':
            key=f"{meta['diseno']}/{meta['vista']}"
            train,cal=buckets.setdefault(key,([],[]))
            if part=='cal':
                cal.append((file,piece))
            else:
                train.append(file)
    return {key:(train,cal) for key,(train,cal) in buckets.items() if train},test


def train(files,side,ratio):
    model,tensor,predict=model_runner('patchcore')
    np.random.seed(12);torch.manual_seed(12)
    with torch.no_grad():
        model.train()
        for file in files:
            # Use identical automatic segmentation and resolution at fit and inference.
            seg=segment(load_rgb(DATA/'fotos'/file))
            if seg is None or not seg.orientation_confident:
                raise ValueError(f'Segmentación de referencia no disponible: {file}')
            model(tensor(square(seg.model_image,side)[0]).unsqueeze(0))
        model.subsample_embedding(sampling_ratio=ratio)
    return model,predict


def run_experiment(review=None):
    cv2.setNumThreads(2)
    raw=json.loads((OUT/'inventario_grabcut.json').read_text(encoding='utf-8'))
    records={r['archivo']:r for r in raw}
    banks,test=assemble(records,review)
    if not banks or any(not fit for fit,_ in banks.values()):
        raise ValueError('No hay referencias con una segmentación utilizable.')
    configs=(DEFAULT,) if review else CONFIGS
    dest=OUT/'qa_confirmada' if review else OUT
    dest.mkdir(exist_ok=True)
    bank_info={};rows=[]
    for key,(files,cal) in banks.items():
        assert not set(files).intersection(test) and not {file for file,_ in cal}.intersection(test)
        print(key,'train',files,'cal',cal,flush=True)
        for side,ratio in configs:
            folder=dest/'mapas'/key.replace('/','_')/f'{side}_{int(ratio*100)}'
            folder.mkdir(parents=True,exist_ok=True)
            model,predict=train(files,side,ratio)
            calibration={}
            for file,piece in cal:
                seg=segment(load_rgb(DATA/'fotos'/file))
                if seg is not None and seg.orientation_confident:
                    score=infer(predict,seg,side)[0]
                    calibration[piece]=max(calibration.get(piece,0),score)
            cutoff=float(np.quantile(list(calibration.values()),.95)) if len(calibration)>1 else None
            if (side,ratio)==DEFAULT:
                cache=dest/(key.replace('/','_')+'.pt')
                torch.save({'bank':model.memory_bank.cpu(),'side':side,'ratio':ratio,
                            'threshold':cutoff,'key':key,'refs':files,'cal':cal},cache)
                bank_info[key]=cache.name
            for file,qa in test.items():
                meta=records[file]
                cohort=meta['diseno']+'/'+meta['vista']
                row=dict(archivo=file,banco=key,res=side,coreset=ratio,qa=qa,
                         parches=len(model.memory_bank),cohorte=cohort)
                rgb=load_rgb(DATA/'fotos'/file)
                start=perf_counter();seg=segment(rgb);prep=1000*(perf_counter()-start)
                if seg is None or not seg.orientation_confident:
                    row.update(veredicto='REVISAR_SEGMENTACION',pre_ms=prep,inferencia_ms=None,score=None,cajas=[])
                else:
                    start=perf_counter();score,heat=infer(predict,seg,side);ms=1000*(perf_counter()-start)
                    compatible=cohort==key
                    applied=cutoff if compatible else None
                    zones,over,boxes=output(rgb,seg,heat,applied)
                    label='REVISAR_FUERA_DE_BANCO' if not compatible else 'REVISAR_SIN_CALIBRAR'
                    if applied is not None:
                        label='DEFECTO' if score>applied else 'OK'
                    for suffix,img in [('mapa',over),('segmento',zones)]:
                        photo=Image.fromarray(img);photo.thumbnail((720,540))
                        photo.save(folder/f'{Path(file).stem}_{suffix}.jpg',quality=88)
                    row.update(veredicto=label,pre_ms=prep,inferencia_ms=ms,score=score,cajas=boxes,
                               mapa=(folder/f'{Path(file).stem}_mapa.jpg').relative_to(dest).as_posix())
                rows.append(row)
            print(side,ratio,len(model.memory_bank),'resultados',len(test),flush=True)
    (dest/'bancos.json').write_text(json.dumps(bank_info,indent=2),encoding='utf-8')
    (dest/'resultados.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')


def load_bank(path):
    saved=torch.load(path,weights_only=True,map_location='cpu')
    model,_,predict=model_runner('patchcore')
    model.memory_bank=saved.pop('bank')
    return saved,predict


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--qa',type=Path)
    run_experiment(parser.parse_args().qa)
