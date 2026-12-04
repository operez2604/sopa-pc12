import csv
import html
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps

from segmentar_pc12 import segment
from experimentar import DATA, ROWS

OUT=DATA/'opt_patchcore'
REFERENCES={
    'lisa_angular/cara': [2667,2669,2683,2691,2694,2697,2701,2706,2709,2713,2721],
}
HOLDOUT=[2726,2739,2767,2816,2833,2842,2850,2852,2854,2860,2869,2878]
FAMILIES={'G01':'texturizada_metal','G02':'texturizada_fondo_variable','G03':'lisa_angular',
          'G04':'lisa_angular','G05':'texturizada_metal','G06':'texturizada_metal',
          'G07':'texturizada_metal','G08':'lisa_redondeada'}
VIEW={'texturizada_con_elementos_metalicos':'cara','cara_lisa':'cara','perfil_oblicuo':'perfil_oblicuo',
      'texturizada_oblicua':'oblicua','cara_lisa_con_occlusion':'ocluida','texturizada_fondo_variable':'cara'}


def inspect(method='grabcut'):
    cv2.setNumThreads(2)
    path=OUT/method
    path.mkdir(parents=True,exist_ok=True)
    records=[]
    for file,row in ROWS.items():
        image_path=DATA/'fotos'/file
        with Image.open(image_path) as original:
            rgb=np.array(ImageOps.exif_transpose(original).convert('RGB'))
        start=perf_counter()
        seg=segment(rgb,method)
        elapsed=1000*(perf_counter()-start)
        n=int(Path(file).stem.split('_')[-1])
        group=row['grupo_visual_provisional']
        view=VIEW.get(row['vista_provisional'],'desconocida')
        suspect=bool(row['observacion']) or group=='G08' or n in (2794,2795,2796,2797,2798,2799,2827,2828) or group in ('G02','G07')
        record=dict(archivo=file,grupo_visual=group,diseno=FAMILIES[group],vista=view,estado_QA=row['estado_QA'],
                    observacion=row['observacion'],bloque_con_riesgo=suspect,segmento_generado=seg is not None,
                    seg_ms=round(elapsed,2),orientacion_confiable=bool(seg and seg.orientation_confident),
                    vista_banco_propuesta=False)
        if seg:
            if method=='grabcut':
                display=np.full_like(rgb,105)
                for region in (seg.handle,seg.joint,seg.blade):
                    display[region]=rgb[region]
                preview=Image.fromarray(display)
                preview.thumbnail((310,232))
                preview.save(path/file,quality=87)
                Image.fromarray(seg.model_image).save(path/f'{n}_cacha.jpg',quality=92)
            hash_bits=cv2.resize(cv2.cvtColor(seg.model_image,cv2.COLOR_RGB2GRAY),(9,8))
            dhash=int(''.join(str(int(x)) for x in (hash_bits[:,1:]>hash_bits[:,:-1]).ravel()),2)
            record.update(dhash=f'{dhash:016x}', angulo=round(seg.axis_degrees,1),
                          union=bool(seg.joint.any()),hoja=bool(seg.blade.any()))
        records.append(record)
    attach_similarity(records)
    for r in records:
        num=int(Path(r['archivo']).stem.split('_')[-1])
        r['vista_banco_propuesta']=(num in REFERENCES.get(f"{r['diseno']}/{r['vista']}",[])
                                     and r['segmento_generado'] and r['orientacion_confiable']
                                     and not r['bloque_con_riesgo'])
    (OUT/f'inventario_{method}.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print(method,len(records),sum(r['segmento_generado'] for r in records),sum(r['orientacion_confiable'] for r in records),flush=True)
    if method=='grabcut':
        gallery(records)


def attach_similarity(records):
    representatives={}
    for r in records:
        r['grupo_similitud']=None
        r['vecino_similar']=None
        r['distancia_hash_minima']=None
        if not r.get('dhash'):
            continue
        key=(r['diseno'],r['vista'])
        members=[other for other in records if other is not r and other.get('dhash')
                 and (other['diseno'],other['vista'])==key]
        value=int(r['dhash'],16)
        distance=lambda entry:(value^int(entry['dhash'],16)).bit_count()
        if members:
            closest=min(members,key=distance)
            r['vecino_similar']=closest['archivo']
            r['distancia_hash_minima']=distance(closest)
        centers=representatives.setdefault(key,[])
        representative=next((entry for entry in centers if distance(entry)<=10),None)
        if representative is None:
            centers.append(r)
            representative=r
        r['grupo_similitud']=representative['archivo']


def gallery(records):
    picked=[r for r in records if r['vista_banco_propuesta']]
    ordered=picked+[r for r in records if not r['vista_banco_propuesta']]
    cards=[]
    for r in ordered:
        f=r['archivo']
        n=int(Path(f).stem.split('_')[-1])
        image=f'grabcut/{f}' if (OUT/'grabcut'/f).is_file() else f'../miniaturas/{f}'
        notes=html.escape(r['observacion'])
        marker='Candidata para QA' if r['vista_banco_propuesta'] else 'Reservada / no propuesta'
        similarity=html.escape(r.get('grupo_similitud') or 'Sin segmento')
        cards.append(f'<article data-picked="{str(r["vista_banco_propuesta"]).lower()}"><b>{f}</b> · {r["grupo_visual"]}<p>{r["diseno"]} · {r["vista"]} · {marker}</p><small>Grupo visual por similitud · {similarity}</small><div><a href="../fotos/{f}"><img src="../miniaturas/{f}" loading="lazy" alt="Original"></a><a href="{image}"><img src="{image}" loading="lazy" alt="Segmentación"></a></div><p>{notes}</p><label>ID de pieza <input name="pieza"></label><label>QA <select name="qa"><option>UNKNOWN</option><option>OK</option><option>DEFECTO</option><option>EXCLUIR</option></select></label><label>Partición <select name="split"><option></option><option>train</option><option>cal</option><option>test</option></select></label></article>')
    page='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>PC12 · Selección de referencias</title><style>body{background:#eef3f5;font:16px system-ui;color:#14283b;margin:18px}
header{background:#eef3f5;position:sticky;top:0;padding:5px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:10px}
article{border:1px solid #ccd8df;background:white;border-radius:8px;padding:8px}article img{width:48%;height:132px;object-fit:contain}
label{display:block;padding:4px}</style><header><h1>PC12 · Revisión de referencias</h1>
<p>Confirma tanto el estado de la pieza como el ID físico. Reutiliza el mismo ID en todas sus vistas y asígnalo a una sola partición.</p>
<label><input id="all" type="checkbox"> Mostrar las 211 fotos</label><button id="save">Exportar CSV de revisión</button>
</header><main>'''+''.join(cards)+'''</main><script>
const cards=[...document.querySelectorAll("article")];
const all=document.querySelector("#all");
const key="pc12-qa-patchcore-v1";
let saved={};
try{saved=JSON.parse(localStorage.getItem(key)||"{}");}catch{}
for(const card of cards){
 const id=card.querySelector("b").textContent;
 for(const input of card.querySelectorAll("input,select")){
   if(saved[id]?.[input.name]!==undefined)input.value=saved[id][input.name];
   input.addEventListener("input",()=>{
     (saved[id]??={})[input.name]=input.value;
     try{localStorage.setItem(key,JSON.stringify(saved));}catch{}
   });
 }
}
const refresh=()=>{for(const card of cards)card.hidden=!all.checked&&card.dataset.picked!=="true";};
all.onchange=refresh; refresh();
document.querySelector("#save").onclick=()=>{
 const fields=["pieza","qa","split"];
 const rows=[["archivo",...fields],...cards.map(c=>[c.querySelector("b").textContent,...fields.map(f=>c.querySelector('[name="'+f+'"]').value)])];
 const csv=rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\\r\\n");
 const a=document.createElement("a"); a.download="qa_patchcore.csv";
 a.href=URL.createObjectURL(new Blob(["\\ufeff",csv],{type:"text/csv;charset=utf-8"})); a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
</script></html>'''
    (OUT/'referencias.html').write_text(page,encoding='utf-8')
    fields=list(dict.fromkeys(k for r in records for k in r))
    with (OUT/'inventario.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader();writer.writerows(records)
    print('Referencias propuestas:',[r['archivo'] for r in picked],flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('metodo',choices=('color','grabcut'))
    inspect(p.parse_args().metodo)
