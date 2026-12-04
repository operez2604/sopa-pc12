"""Isolated December evaluation. Sequence groups are not physical IDs."""
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from sklearn.preprocessing import StandardScaler

from integrar_diciembre import OUT,dump
from experimentar import model_runner,square
from optimizar_patchcore import infer,output,load_rgb
from segmentar_pc12 import segment

SIDE=384
BINARY_SIDE=240


def prepare(file):
    return segment(load_rgb(file))


def embedding(model,tensor,seg):
    with torch.inference_mode():
        features=model.feature_extractor(tensor(square(seg.model_image,BINARY_SIDE)[0]).unsqueeze(0))['layer3'][0]
        return torch.cat((features.mean((-2,-1)),features.amax((-2,-1)))).numpy()


def fit_patch(files):
    model,tensor,_=model_runner('patchcore')
    np.random.seed(12);torch.manual_seed(12)
    model.train()
    with torch.no_grad():
        for seg in files:
            model(tensor(square(seg.model_image,SIDE)[0]).unsqueeze(0))
        model.subsample_embedding(sampling_ratio=.02)
    return model.memory_bank.cpu()


def fit_binary(model,tensor,train):
    x=np.stack([embedding(model,tensor,seg) for seg,_ in train])
    y=np.array([y for _,y in train])
    assert set(y)=={0,1}
    standard=StandardScaler().fit(x)
    head=LogisticRegression(C=.25,class_weight='balanced',max_iter=500,random_state=12).fit(standard.transform(x),y)
    coefficients=head.coef_[0]/standard.scale_
    offset=float(head.intercept_[0]-standard.mean_@coefficients)
    np.savez(OUT/'binario.npz',coef=coefficients,offset=offset)
    return coefficients,offset


def probability(model,tensor,seg,coefficients,offset):
    logit=float(embedding(model,tensor,seg)@coefficients+offset)
    return 1/(1+np.exp(-np.clip(logit,-60,60)))


def run():
    cv2.setNumThreads(2)
    dataset=json.loads((OUT/'grupos.json').read_text(encoding='utf-8'))
    fit_roles=('referencia_provisional','ajuste_supervisado')
    test_roles=('reserva_diseno_redondeado','diagnostico_identidad_no_confirmada')
    assert not {r['toma'] for r in dataset if r['rol'] in fit_roles}&{r['toma'] for r in dataset if r['rol'] in test_roles}
    assert not {r['diseno'] for r in dataset if r['rol'] in fit_roles}&{r['diseno'] for r in dataset if r['rol']==test_roles[0]}
    model,tensor,predict=model_runner('patchcore')
    references=defaultdict(list)
    supervised=[]
    fit_audit=[]
    for r in dataset:
        if r['rol'] not in fit_roles:continue
        seg=prepare(OUT/r['foto'])
        valid=seg is not None and seg.orientation_confident
        fit_audit.append(dict(id=r['id'],archivo=r['archivo_interno'],diseno=r['diseno'],
                              grupo=r['grupo_visual'],rol=r['rol'],usada=valid))
        if not valid:continue
        supervised.append((seg,int(r['etiqueta_equipo']!='OK')))
        if r['rol']=='referencia_provisional':
            references[r['diseno']].append((r['id'],seg))
    dump(OUT/'ajuste.csv',fit_audit)
    bank_files={}
    memories={}
    for design,refs in references.items():
        if len(refs)<2:continue
        bank=fit_patch([seg for _,seg in refs])
        key=f'{design}/cara'
        profile={'bank':bank,'side':SIDE,'ratio':.02,'threshold':None,'key':key,
                 'refs':[ident for ident,_ in refs],'cal':[]}
        file=f'patchcore_{design}.pt'
        torch.save(profile,OUT/file)
        bank_files[key]=file
        memories[design]=bank
        print('Banco',design,len(refs),len(bank),flush=True)
    assert memories
    (OUT/'bancos.json').write_text(json.dumps(bank_files,indent=2),encoding='utf-8')
    coefficients,offset=fit_binary(model,tensor,supervised)
    print('Binario',len(supervised),'OK',sum(y==0 for _,y in supervised),flush=True)
    dest=OUT/'mapas'
    dest.mkdir(exist_ok=True)
    results=[]
    for r in dataset:
        if r['rol'] not in test_roles:continue
        row=dict(id=r['id'],archivo=r['archivo_interno'],equipo=r['etiqueta_equipo'],grupo=r['grupo_visual'],
                 diseno=r['diseno'],vista=r['vista'],rol=r['rol'],toma=r['toma'])
        results.append(row)
        start=perf_counter()
        seg=prepare(OUT/r['foto'])
        row['pre_ms']=round((perf_counter()-start)*1000,2)
        if seg is None or not seg.orientation_confident:
            row['estado']='REVISAR_SEGMENTACION'
            continue
        design=r['diseno']
        bank=design if design in memories else ('metal' if r['vista'].startswith('perfil') and 'metal' in memories else next(iter(memories)))
        model.memory_bank=memories[bank]
        start=perf_counter();score,heat=infer(predict,seg,SIDE)
        row['patch_ms']=round((perf_counter()-start)*1000,2)
        start=perf_counter();p=probability(model,tensor,seg,coefficients,offset)
        row['binario_ms']=round((perf_counter()-start)*1000,2)
        zones,overlay,boxes=output(seg.image,seg,heat)
        for key,im in [('segmento',zones),('mapa',overlay)]:
            path=dest/f'{r["id"]}_{key}.jpg'
            thumb=Image.fromarray(im);thumb.thumbnail((760,570));thumb.save(path,quality=90)
            row[key]=path.relative_to(OUT).as_posix()
        row.update(estado='REVISAR',banco=bank+'/cara',
                   compatible=design==bank and r['vista']=='cara',
                   patch_score=score,patch_cajas=boxes,binario=p,binario_exploratorio='DEFECTO' if p>=.5 else 'OK')
        print(r['id'],r['rol'],round(score,2),round(float(p),3),flush=True)
    dump(OUT/'resultados.csv',results)
    (OUT/'resultados.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
    eligible=[r for r in results if r['rol']==test_roles[0] and 'binario' in r]
    stats={'piezas_fisicas_confirmadas':0,'alcance':'descriptivo por foto, G08 y 2268–2272; QA provisional',
           'total_reserva':sum(r['rol']==test_roles[0] for r in results),'predicciones_reserva':len(eligible)}
    if {r['equipo']=='OK' for r in eligible}=={False,True}:
        y=[r['equipo']!='OK' for r in eligible]
        pred=[r['binario']>=.5 for r in eligible]
        precision,recall,f1,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
        stats.update(matriz=confusion_matrix(y,pred,labels=[False,True]).tolist(),
                     accuracy=float(accuracy_score(y,pred)),precision=float(precision),recall=float(recall),f1=float(f1))
    (OUT/'metricas_descriptivas.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(stats,flush=True)


if __name__=='__main__':run()
