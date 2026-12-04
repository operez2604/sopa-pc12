"""Visual groups and review plan for PC12 photos labeled by the visiting team."""
import json
from collections import defaultdict
from pathlib import Path
from integrar_diciembre import OUT,ROWS,dump

ANGULAR_OK={2160,2162,2163,2165,2167,2168,2169,2170,2171,2173,2175,2176,2177,2178,2181,2182,2184,2186,2187,2192}
METAL_OK={2197,2198,2199,2201,2202,2203,2204,2205,2206}
TRAIN_ABOLLADURA={2208,2210,2212,2214,2217,2219,2221,2223,2226,2228,2230,2232,2234,2236,2239,2242,
                  2667,2669,2671,2673,2675,2677,2679,2681,2683,2685,2687,2689}
TEST_REDONDA={2268,2269,2270,2271,2272,2850,2852,2854,2856,2858,2860,2869}
PRUEBAS_DEFECTO={2244,2245,2246,2248,2250,2252,2255,2258,2262,2300,2302,2305,2307,
                  2736,2739,2743,2747,2752,2757,2770,2782,2816,2833,2842,2850,2852,2854,2860,2864}


def classify(item):
    n=item['id_nominal'] or -1
    label=item['etiqueta_equipo']
    previous=ROWS.get(f'IMG_{n}.jpg',{})
    old=previous.get('grupo_visual_provisional')
    if old:
        design={'G01':'metal','G02':'texturizada','G03':'angular','G04':'angular',
                'G05':'metal','G06':'metal','G07':'metal','G08':'redondeada'}[old]
        view=previous['vista_provisional']
        view=('perfil' if 'perfil' in view else 'oblicua' if 'oblicua' in view
              else 'ocluida' if 'occlusion' in view else 'cara')
        return design,view,old
    if 2160<=n<=2192:
        return 'angular','ocluida' if n==2166 else 'cara','2160–2192'
    if 2197<=n<=2207:
        return 'metal','perfil' if n in (2200,2207) else 'cara','2197–2207'
    if 2208<=n<=2243:
        return 'metal','cara','2208–2243'
    if 2244<=n<=2267:
        return 'indeterminado','perfil_en_mano' if n in (2246,2247,2251,2252,2253,2254,2262,2263) else 'perfil','2244–2267'
    if 2268<=n<=2272:
        return 'redondeada','cara','2268–2272'
    if 2300<=n<=2307:
        return 'indeterminado','sin_confirmar','2300–2307'
    return 'indeterminado','sin_confirmar','sin_confirmar'


def build():
    rows=json.loads((OUT/'inventario.json').read_text(encoding='utf-8'))
    labels=defaultdict(set)
    for r in rows:
        if r['etiqueta_equipo']:labels[r['toma']].add(r['etiqueta_equipo'])
    output=[]
    picked=set()
    for r in rows:
        design,view,group=classify(r)
        known=sorted(labels[r['toma']])
        r.update(diseno=design,vista=view,grupo_visual=group,etiquetas_toma='|'.join(known),rol='')
        if r['fuente']=='base_211':
            meta=ROWS[Path(r['archivo_interno']).name]
            output.append(dict(meta,etiquetas_equipo=r['etiquetas_toma'],toma=r['toma'],
                               diseno=design,vista_modelo=view))
            continue
        if len(known)!=1 or r['toma'] in picked:
            r['rol']='copia_o_conflicto'
            continue
        n=r['id_nominal']
        if (design=='angular' and n in ANGULAR_OK or design=='metal' and n in METAL_OK) and r['etiqueta_equipo']=='OK':
            r['rol']='referencia_provisional'
        elif r['etiqueta_equipo']=='abolladura' and n in TRAIN_ABOLLADURA:
            r['rol']='ajuste_supervisado'
        elif n in TEST_REDONDA and design=='redondeada':
            r['rol']='reserva_diseno_redondeado'
        elif n in PRUEBAS_DEFECTO and r['etiqueta_equipo']!='OK':
            r['rol']='diagnostico_identidad_no_confirmada'
        if r['rol']:picked.add(r['toma'])
    by_role={}
    for r in rows:
        if r['rol'] in ('referencia_provisional','ajuste_supervisado','reserva_diseno_redondeado'):
            if by_role.setdefault(r['grupo_visual'],r['rol'])!=r['rol']:
                # Supervised training combines positive and negative blocks, but
                # no block reserved for test is assigned a training role.
                assert 'reserva_diseno_redondeado' not in (by_role[r['grupo_visual']],r['rol'])
    dump(OUT/'inventario_base_actualizado.csv',output)
    dump(OUT/'inventario_clasificado.csv',rows)
    (OUT/'grupos.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__':build()
