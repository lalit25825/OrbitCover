import zipfile
import numpy as np
from features import DATA, encoder, encode, rgb, hist

def main():
    net = encoder()
    labels, rows, base, seen, names = [], [], [], set(), []
    with zipfile.ZipFile(DATA / "euro.zip") as z:
        paths = sorted(p for p in z.namelist() if p.lower().endswith(".jpg") and "__MACOSX" not in p)
        assert len(paths)==27000, len(paths)
        for start in range(0,len(paths),48):
            images = []
            for path in paths[start:start+48]:
                im = rgb(z.read(path))
                key = hash(im.tobytes())
                if key in seen:
                    continue
                seen.add(key)
                images.append(im)
                names.append(path)
                labels.append(path.split("/")[-2])
                base.append(hist(im))
            if images:
                rows.append(encode(net, images))
            if start % 1200 == 0:
                print(start, "of", len(paths), flush=True)
    np.savez(DATA / "features.npz", x=np.vstack(rows), hist=np.asarray(base),
             labels=labels, files=names)

if __name__ == "__main__":
    main()

