import csv,json,hashlib,re,zipfile
from pathlib import Path
from io import BytesIO
from collections import defaultdict
import cv2
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from pillow_heif import register_heif_opener
from experimentar import DATA,ROWS

OUT=DATA/'qa_diciembre'
SOURCES={'Buenos.zip':'OK','Desfase.zip':'desfase','Abolladura.zip':'abolladura','OneDrive_2026-12-02.zip':'mal_desbarbado'}

def dump(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)

def extract():
    register_heif_opener()
    original=OUT/'originales'; converted=OUT/'fotos';thumbs=OUT/'miniaturas'
    for folder in (original,converted,thumbs):folder.mkdir(parents=True,exist_ok=True)
    assets=[];vectors=[];pixels=[]
    def append(im, raw, key,source,member,label,decoded):
        normalized=ImageOps.exif_transpose(im).convert('RGB')
        arr=np.asarray(normalized)
        px=hashlib.sha256(str(arr.shape).encode()+arr.tobytes()).hexdigest()
        ex=im.getexif()
        extra=ex.get_ifd(34665)
        stamp=str(extra.get(36867) or ex.get(306) or '')
        thumb=np.asarray(normalized.resize((64,64)))
        gray=cv2.cvtColor(thumb,cv2.COLOR_RGB2GRAY)
        vec=cv2.dct(gray.astype(np.float32))[:8,:8].ravel()
        bits=vec>np.median(vec[1:]);bits[0]=False
        vectors.append(bits);pixels.append(thumb)
        match=re.search(r'IMG[_ -]?(\d+)',Path(member).stem,re.I)
        assets.append(dict(id=key,fuente=source,archivo_interno=member,etiqueta_equipo=label,
                           id_nominal=int(match[1]) if match else None,
                           sha256_original=hashlib.sha256(raw).hexdigest(),sha256_pixeles=px,
                           ancho=normalized.width,alto=normalized.height,exif_fecha=stamp,
                           foto=decoded,original=str(('originales/'+source+'/'+Path(member).name) if source in SOURCES else decoded),
                           id_pieza_confirmado=''))
        t=normalized.copy();t.thumbnail((245,175));t.save(thumbs/(key+'.jpg'),quality=90)
        return normalized,im.info.get('icc_profile')
    for i,(file,meta) in enumerate(ROWS.items()):
        path=DATA/'fotos'/file;raw=path.read_bytes()
        with Image.open(BytesIO(raw)) as im:append(im,raw,f'base_{i:03}','base_211',file,'',f'../fotos/{file}')
    for source,label in SOURCES.items():
        folder=original/source;folder.mkdir(exist_ok=True)
        path=Path.home()/'Downloads'/source
        with zipfile.ZipFile(path) as z:
            members=[x for x in z.infolist() if not x.is_dir()]
            assert len({Path(m.filename).name.casefold() for m in members})==len(members)
            for i,m in enumerate(members):
                raw=z.read(m)
                (folder/Path(m.filename).name).write_bytes(raw)
                key=f'{label}_{i:03}'
                target=converted/(key+'.jpg')
                with Image.open(BytesIO(raw)) as im:
                    normalized,icc=append(im,raw,key,source,m.filename,label,'fotos/'+target.name)
                    if im.format=='JPEG' and im.getexif().get(274,1)==1:
                        target.write_bytes(raw)
                    else:
                        kwargs={} if not icc else {'icc_profile':icc}
                        normalized.save(target,quality=97,subsampling=0,**kwargs)
        print(source,len(members),flush=True)
    parent=list(range(len(assets)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    duplicates=[]
    bits=np.stack(vectors)
    for i,r in enumerate(assets):
        near=np.flatnonzero((bits[:i]!=bits[i]).sum(1)<=10)
        same=[j for j,b in enumerate(assets[:i]) if (r['id_nominal'] is not None and r['id_nominal']==b['id_nominal']) or r['sha256_original']==b['sha256_original'] or r['sha256_pixeles']==b['sha256_pixeles']]
        for j in sorted(set(near.tolist()+same)):
            s=assets[j]
            d=int((bits[i]!=bits[j]).sum())
            mae=float(np.abs(pixels[i].astype(np.int16)-pixels[j]).mean())
            corr=float(np.corrcoef(pixels[i].ravel(),pixels[j].ravel())[0,1])
            same_name=r['id_nominal'] is not None and r['id_nominal']==s['id_nominal']
            if r['sha256_original']==s['sha256_original']:kind='bytes_identicos'
            elif r['sha256_pixeles']==s['sha256_pixeles']:kind='pixeles_identicos'
            elif d<=5 and mae<=9 and corr>=.975:kind='misma_toma_probable'
            elif same_name:kind='nombre_sin_equivalencia_automatica'
            elif d<=9 and mae<=20 and corr>=.93:kind='vista_muy_similar'
            else:continue
            duplicates.append(dict(a=r['id'],b=s['id'],tipo=kind,mismo_numero=same_name,distancia=d,mae=round(mae,3),correlacion=round(corr,4)))
            if kind in ('bytes_identicos','pixeles_identicos','misma_toma_probable'):
                # Distinct filenames can be nearly adjacent burst views. Keep them separate
                # unless bytes/pixels coincide or same-shot evidence is very strong.
                if same_name or kind!='misma_toma_probable' or (mae<2 and corr>.997):
                    parent[root(i)]=root(j)
    for i,r in enumerate(assets):r['toma']=assets[root(i)]['id']
    (OUT/'inventario.json').write_text(json.dumps(assets,ensure_ascii=False,indent=2),encoding='utf-8')
    dump(OUT/'inventario.csv',assets);dump(OUT/'coincidencias.csv',duplicates)
    labeled=[r for r in assets if r['etiqueta_equipo']]
    for label in SOURCES.values():
        subset=sorted([r for r in labeled if r['etiqueta_equipo']==label],key=lambda r:r['id_nominal'] or -1)
        for start in range(0,len(subset),48):
            sheet=Image.new('RGB',(1080,((len(subset[start:start+48])+7)//8)*113),'white')
            draw=ImageDraw.Draw(sheet)
            for i,r in enumerate(subset[start:start+48]):
                im=Image.open(thumbs/(r['id']+'.jpg'));im.thumbnail((132,94))
                x,y=i%8*135,i//8*113
                sheet.paste(im,(x,y))
                draw.text((x,y+94),str(r['id_nominal'] or Path(r['archivo_interno']).stem)[:20],fill='black')
            sheet.save(OUT/f'contacto_{label}_{start//48+1}.jpg',quality=94)
    print('Fuentes',len(assets),'tomas',len({r['toma'] for r in assets}),'pares',len(duplicates),flush=True)

if __name__=='__main__':extract()
