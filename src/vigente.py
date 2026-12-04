"""PC12 evaluation by whole provisional capture groups."""
import json
import statistics
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from agrupar_diciembre import OUT
from integrar_diciembre import dump
from experimentar import ROOT,model_runner,square
from modelos_diciembre import embedding,probability,fit_patch,SIDE
from optimizar_patchcore import infer,load_rgb,output
from segmentar_pc12 import segment

MODELS=ROOT/'modelos'
RES=ROOT/'entregables'/'recursos'
PROBE=RES/'prueba'
FOLDS={
 'A':{'train':{'angular_bueno','metal_temprano'},'cal':{'redondeada'},
      'test':{'angular_abolladura','metal_tardio','perfil_intercalado'}},
 'B':{'train':{'angular_bueno','angular_abolladura','metal_tardio'},'cal':{'metal_temprano'},
      'test':{'redondeada'}},
}
def group(r):
    return {'2160–2192':'angular_bueno','2197–2207':'metal_temprano','2208–2243':'metal_temprano',
            '2268–2272':'redondeada','G08':'redondeada','G03':'angular_abolladura',
            'G05':'metal_tardio','G06':'metal_tardio','G07':'metal_tardio',
            '2300–2307':'metal_tardio','2244–2267':'perfil_intercalado'}[r['grupo_visual']]

def segment_current(rgb):
    h,w=rgb.shape[:2]
    if max(h,w)>1440:
        rgb=cv2.resize(rgb,None,fx=1440/max(h,w),fy=1440/max(h,w),interpolation=cv2.INTER_AREA)
    s=segment(rgb)
    if s is not None and s.orientation_confident:return s,'estandar'
    alternate=segment(rgb,method='color',profile=True)
    if alternate is not None and alternate.orientation_confident:return alternate,'perfil'
    return None,'abstencion'

def stats(entries,field):
    result={'n':len(entries)}
    if not entries:return result
    y=[r['etiqueta']!='OK' for r in entries]
    p=[r[field]=='DEFECTO' for r in entries]
    a,b,c,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
    result.update(matriz=confusion_matrix(y,p,labels=[False,True]).tolist(),accuracy=accuracy_score(y,p),
                  precision=a,recall=b,f1=c,ambas_clases=len(set(y))==2)
    return result

def run():
    cv2.setNumThreads(2)
    for path in (MODELS,PROBE):path.mkdir(parents=True,exist_ok=True)
    items=json.loads((OUT/'grupos.json').read_text(encoding='utf-8'))
    curated={}
    for r in items:
        if not r['etiqueta_equipo'] or '|' in r['etiquetas_toma']:continue
        curated.setdefault(r['toma'],r)
    rows=list(curated.values())
    for r in rows:r['grupo_provisional']=group(r)
    model,to_tensor,predict=model_runner('patchcore')
    model.eval()
    ready={}; coverage=[]
    for r in rows:
        t=perf_counter()
        rgb=load_rgb(OUT/r['foto'])
        # UI and batch use this same resize and segmentation.
        seg,path=segment_current(rgb)
        dt=(perf_counter()-t)*1000
        coverage.append(dict(id=r['id'],archivo=r['archivo_interno'],etiqueta=r['etiqueta_equipo'],
                             grupo=r['grupo_provisional'],diseno=r['diseno'],vista=r['vista'],segmentacion=path,pre_ms=dt))
        if seg is not None:
            # Keep float-free masks and small inputs only on disk/in memory as needed.
            vector=embedding(model,to_tensor,seg)
            ready[r['id']]=(seg.model_image,vector)
    dump(RES/'cobertura.csv',coverage)
    print('Cobertura',Counter(r['segmentacion'] for r in coverage),flush=True)
    from types import SimpleNamespace
    out=[];leader={};live={}
    index={r['id']:r for r in coverage}
    for fold,roles in FOLDS.items():
        assert len(set.union(*roles.values()))==sum(map(len,roles.values()))
        sets={split:[r for r in rows if r['grupo_provisional'] in groups]
              for split,groups in roles.items()}
        train=[r for r in sets['train'] if r['id'] in ready and 'ocluida' not in r['vista'] and 'en_mano' not in r['vista']]
        # Each label has equal total weight, divided equally among its provisional groups.
        class_groups={value:{r['grupo_provisional'] for r in train if (r['etiqueta_equipo']!='OK')==value} for value in (False,True)}
        counts=Counter((r['grupo_provisional'],r['etiqueta_equipo']!='OK') for r in train)
        x=np.stack([ready[r['id']][1] for r in train])
        y=np.array([r['etiqueta_equipo']!='OK' for r in train])
        weights=np.array([1/(len(class_groups[label])*counts[r['grupo_provisional'],label]) for r,label in zip(train,y)])
        weights*=len(y)/weights.sum()
        normalizer=StandardScaler().fit(x,sample_weight=weights)
        head=LogisticRegression(C=.15,max_iter=500,random_state=12).fit(normalizer.transform(x),y,sample_weight=weights)
        coef=head.coef_[0]/normalizer.scale_
        bias=float(head.intercept_[0]-normalizer.mean_@coef)
        if fold=='A':np.savez(MODELS/'binario.npz',coef=coef,offset=bias)
        fit=defaultdict(list)
        for r in train:
            if r['etiqueta_equipo']=='OK' and r['vista']=='cara':
                fit[r['diseno']].append(r)
        memories={}
        cutoffs={}
        for design,refs in fit.items():
            memories[design]=fit_patch([SimpleNamespace(model_image=ready[r['id']][0]) for r in refs])
            model.memory_bank=memories[design]
            raw=[]
            for r in sets['cal']:
                if r['etiqueta_equipo']!='OK' or r['vista']!='cara' or r['id'] not in ready:continue
                seg,_=segment_current(load_rgb(OUT/r['foto']))
                raw.append(infer(predict,seg,SIDE)[0])
            if not raw:raise ValueError('Sin normales procesables en calibración')
            cutoffs[design]=float(np.quantile(raw,.90))
            if fold=='A':
                file=f'patchcore_{design}.pt'
                torch.save(dict(bank=memories[design],side=SIDE,ratio=.02,threshold=cutoffs[design],
                                experimental=True,key=f'{design}/cara',refs=[r['id'] for r in refs]),MODELS/file)
                live[f'{design}/cara']=file
        for r in sets['test']:
            base=index[r['id']]
            row=dict(base,fold=fold,patchcore='REVISAR',resnet='REVISAR')
            out.append(row)
            if r['id'] not in ready:continue
            img=load_rgb(OUT/r['foto'])
            seg,_=segment_current(img)
            design=r['diseno'] if r['diseno'] in memories else ('metal' if r['vista'].startswith('perfil') and 'metal' in memories else next(iter(memories)))
            model.memory_bank=memories[design]
            start=perf_counter(); score,heat=infer(predict,seg,SIDE); patch_ms=(perf_counter()-start)*1000
            start=perf_counter(); p=probability(model,to_tensor,seg,coef,bias); res_ms=(perf_counter()-start)*1000
            cut=cutoffs[design]
            verdict='DEFECTO' if score>cut else 'OK'
            _,over,boxes=output(seg.image,seg,heat,cut if verdict=='DEFECTO' else float('inf'))
            if verdict=='OK':
                # Keep the exploratory heatmap but do not present its peaks as detections.
                boxes=[]
            photo=Image.fromarray(over);photo.thumbnail((670,480))
            mapname=f'{fold}_{r["id"]}.jpg'
            photo.save(PROBE/mapname,quality=86)
            src=Image.open(OUT/'miniaturas'/f'{r["id"]}.jpg').convert('RGB')
            src.save(PROBE/f'{r["id"]}_original.jpg',quality=90)
            row.update(patchcore=verdict,resnet='DEFECTO' if p>=.5 else 'OK',banco=design,
                       compatible=r['diseno']==design and r['vista']=='cara',score_patchcore=score,
                       score_resnet=float(p),umbral_patchcore=cut,patch_ms=patch_ms,resnet_ms=res_ms,
                       cajas=boxes,mapa=f'recursos/prueba/{mapname}',original=f'recursos/prueba/{r["id"]}_original.jpg')
        evaluated=[r for r in out if r['fold']==fold and r['patchcore']!='REVISAR']
        main=[r for r in evaluated if r['compatible']]
        leader[fold]=dict(roles={k:sorted(v) for k,v in roles.items()},train_n=len(train),train_clases=dict(Counter('DEFECTO' if b else 'OK' for b in y)),
                          normal_bancos={k:len(v) for k,v in fit.items()},cal_normales=sum(r['etiqueta_equipo']=='OK' and r['vista']=='cara' and r['id'] in ready for r in sets['cal']),umbrales=cutoffs,test_n=len(sets['test']),
                          test_procesadas=len(evaluated),compatibles=len(main),
                          patchcore=stats(evaluated,'patchcore'),resnet=stats(evaluated,'resnet'),
                          patchcore_compatible=stats(main,'patchcore'),resnet_compatible=stats(main,'resnet'))
        print(fold,leader[fold],flush=True)
    (MODELS/'bancos.json').write_text(json.dumps(live,indent=2),encoding='utf-8')
    dump(RES/'vigente.csv',out)
    (RES/'vigente.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (RES/'metricas.json').write_text(json.dumps(leader,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':run()
