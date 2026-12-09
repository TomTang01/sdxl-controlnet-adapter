"""Sec. 3.4: download the COCO train2017 photos for the latent map L.
Reads the photo list in data/latent_map_3.4/samples.json.
fetches the photos missing from data/coco/train2017/
Photos already on disk are skipped.

    .venv\\Scripts\\python train_map\\download_images_for_latent_map.py

then run train_map\\fit_latent_map.py
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MANIFEST = "data/latent_map_3.4/samples.json"

COCO_URL = "http://images.cocodataset.org/train2017/{}"


def download_photos(manifest, log):
    from PIL import Image

    def fetch(p):
        dest = Path(p["file"])
        if dest.exists():
            return "on disk"
        dest.parent.mkdir(parents=True, exist_ok=True)
        err = None
        for attempt in range(3):
            tmp = dest.with_suffix(".part")
            try:
                with urllib.request.urlopen(COCO_URL.format(dest.name), timeout=60) as r:
                    tmp.write_bytes(r.read())
                with Image.open(tmp) as f:
                    f.verify()
                tmp.replace(dest)
                return "downloaded"
            except Exception as e:
                err = e
                tmp.unlink(missing_ok=True)
                time.sleep(2 * (attempt + 1))
        return f"failed ({err})"

    photos = manifest["photos"]
    with ThreadPoolExecutor(8) as pool:
        status = list(pool.map(fetch, photos))
    n_new = sum(st == "downloaded" for st in status)
    failed = [p["file"] for p, st in zip(photos, status) if st.startswith("failed")]
    if n_new or failed:
        log(f"[photos] {n_new} downloaded, {len(photos) - n_new - len(failed)} already on disk, {len(failed)} failed")
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    os.chdir(HERE)
    log = lambda s: print(s, flush=True)
    manifest = json.loads(Path(MANIFEST).read_text(encoding="utf-8"))
    failed = download_photos(manifest, log)
    log(f"All {len(manifest['photos'])} photos are in data/coco/train2017/.")


if __name__ == "__main__":
    main()
