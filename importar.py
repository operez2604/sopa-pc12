"""Convierte las imágenes etiquetadas del ZIP de SharePoint y conserva su procedencia."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor

CLASSES=['Buenos','Abolladura','Desfase','Mal desbarbado']

def main():
    dest=Path('data/images')
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=[]
        seen=set()
        with ZipFile(sys.argv[1]) as z:
            for member in sorted(z.infolist(),key=lambda m:m.filename):
                parts=Path(member.filename).parts
                category=next((p for p in parts[:-1] if p in CLASSES),None)
                if not category or Path(parts[-1]).suffix.lower() not in ('.heic','.jpeg','.jpg','.png'):
                    continue
                raw=z.read(member)
                sig=hashlib.sha256(raw).hexdigest()
                if (category,sig) in seen:
                    continue
                seen.add((category,sig))
                src=Path(tmp)/(sig+Path(parts[-1]).suffix)
                src.write_bytes(raw)
                work.append((src,category,parts[-1],sig))
        def convert(item):
            src,category,name,sig=item
            path=dest/(sig[:16]+'.jpg')
            subprocess.run(['convert',str(src)+'[0]','-auto-orient','-thumbnail','800x800>','-strip','-quality','92',str(path)],check=True)
            return dict(image=path.as_posix(),category=category,source=name,sha256=sig)
        with ThreadPoolExecutor(3) as executor:
            rows=list(executor.map(convert,work))
    with open('data/inventory.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':
    main()
