"""Ajusta la cabeza multiclase y guarda métricas de prueba con el modelo congelado."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from sklearn.preprocessing import StandardScaler
from vision import describe,make_backbone


def groups(rows):
    parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        parent[root(i)]=root(j)
    # Ráfagas como aproximación: grupos locales por clase, extensión y secuencia numérica.
    buckets=defaultdict(list)
    for i,r in enumerate(rows):
        name=Path(r['source'])
        match=re.fullmatch(r'(.*?)(\d+)',name.stem)
        if match:
            buckets[(r['category'],match[1],name.suffix.lower(),int(match[2])//4)].append(i)
    for group in buckets.values():
        for j in group[1:]:
            union(group[0],j)
    hashes=[]
    for i,r in enumerate(rows):
        with Image.open(r['image']) as im:
            coeff=dctn(np.asarray(im.convert('L').resize((32,32))),norm='ortho')[:8,:8].ravel()
        bits=int.from_bytes(np.packbits(coeff>np.median(coeff)).tobytes(),'big')
        for j,previous in enumerate(hashes):
            if (bits^previous).bit_count()<=4 or rows[j]['sha256']==r['sha256']:
                union(i,j)
        hashes.append(bits)
    return [root(i) for i in range(len(rows))]


def main():
    root=Path('models/active')
    rows=list(csv.DictReader(open('data/inventory.csv',encoding='utf-8')))
    labels=np.array([r['category'] for r in rows])
    ids=np.array(groups(rows))
    split=np.full(len(rows),'excluded',dtype='<U8')
    rng=np.random.default_rng(42)
    for category in sorted(set(labels)):
        eligible=[g for g in np.unique(ids[labels==category]) if len(set(labels[ids==g]))==1]
        if len(eligible)<3:
            raise ValueError(f'Se requieren tres grupos para {category}: {eligible}')
        # Elegir por tamaño de partición, sin utilizar características del modelo.
        total=sum((ids==g).sum() for g in eligible)
        best=None
        for _ in range(500):
            order=rng.permutation(eligible)
            n=max(1,round(.2*len(order))); slices=(order[:n],order[n:2*n],order[2*n:])
            if not len(slices[2]):
                continue
            err=sum(abs(np.isin(ids,part).sum()/total-.2) for part in slices[:2])
            if best is None or err<best[0]:
                best=err,slices
        for key,part in zip(['test','val','train'],best[1]):
            split[np.isin(ids,part)]=key
    for r,g,s in zip(rows,ids,split):
        r.update(group=int(g),split=s)
    manifest=Path('data/manifest.csv')
    with manifest.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    net=make_backbone(root/'extractor.pt')
    features=np.stack([describe(net,Image.open(r['image'])) for r in rows])
    tr,va,te=[split==s for s in ['train','val','test']]
    scale=StandardScaler().fit(features[tr]);xs=scale.transform(features)
    best=None;experiments={}
    for c in [.001,.01,.1,1]:
        clf=LogisticRegression(C=c,class_weight='balanced',max_iter=2000).fit(xs[tr],labels[tr])
        score=f1_score(labels[va],clf.predict(xs[va]),average='macro')
        experiments[str(c)]=score
        if best is None or score>best[0]:
            best=score,c,clf
    _,c,clf=best
    np.savez(root/'classifier.npz',mean=scale.mean_,scale=scale.scale_,coef=clf.coef_,intercept=clf.intercept_)
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    cfg=dict(method='ResNet18 + clasificador supervisado',classes=clf.classes_.tolist(),mode='a',dataset=digest(manifest),code=digest('vision.py'),C=c)
    cfg['version']='PC12-SUP-'+hashlib.sha256((digest(root/'classifier.npz')+digest(root/'extractor.pt')+cfg['dataset']+cfg['code']).encode()).hexdigest()[:10]
    (root/'model.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    predicted=clf.predict(xs[te])
    cats=clf.classes_.tolist()
    metrics=dict(classes=cats,counts={s:dict(Counter(labels[split==s])) for s in set(split)},validation=experiments,
                 confusion=confusion_matrix(labels[te],predicted,labels=cats).tolist(),
                 report=classification_report(labels[te],predicted,labels=cats,output_dict=True,zero_division=0),
                 binary=confusion_matrix(labels[te]!='Buenos',predicted!='Buenos',labels=[False,True]).tolist())
    Path('evidencia/metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False))
    with open('evidencia/test.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['image','real','predicted'])
        w.writerows((r['image'],r['category'],p) for r,p in zip([r for r in rows if r['split']=='test'],predicted))
    print(json.dumps(metrics,ensure_ascii=False))
if __name__=='__main__':
    main()
