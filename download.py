"""Download sources from their publishers and check them against this benchmark."""
from pathlib import Path
import json, urllib.request, hashlib, shutil

root=Path(__file__).parent
(root/'data').mkdir(exist_ok=True)
for name,(url,digest) in json.loads((root/'sources.json').read_text()).items():
    dest=root/'data'/name
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==digest:
        continue
    print("Fetching",name)
    part=dest.with_suffix('.partial')
    with urllib.request.urlopen(url,timeout=180) as src, part.open('wb') as out:
        shutil.copyfileobj(src,out)
    if hashlib.sha256(part.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Source changed or incomplete download: {name}")
    part.replace(dest)
