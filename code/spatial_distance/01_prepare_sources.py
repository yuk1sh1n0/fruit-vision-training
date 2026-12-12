#!/usr/bin/env python3
import argparse, hashlib, json, shutil
from pathlib import Path
from PIL import Image, ImageOps

WF = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
LOCATE = Path(r"D:/date/contemporary file/locateanything_pro_workflow/datasets/v1_reviewed")
OUT = WF / "datasets" / "fruit_search_v2"

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = []
    ann = LOCATE / "annotations.jsonl"
    if ann.exists():
        for line in ann.read_text(encoding="utf-8").splitlines():
            if line.strip(): rows.append(json.loads(line))
    preferred = [r for r in rows if str(r.get("quality_grade", "A")).upper() == "A"] or rows
    source_dir = OUT / "source_references"
    source_dir.mkdir(parents=True, exist_ok=True)
    selected = preferred[:args.limit] if args.limit else preferred
    output = []
    for row in selected:
        src = Path(row.get("image", ""))
        if not src.exists(): continue
        dst = source_dir / src.name
        if not dst.exists(): shutil.copy2(src, dst)
        with Image.open(dst) as im: im = ImageOps.exif_transpose(im); w, h = im.size
        output.append({"source_id": row.get("image_id") or src.stem, "source_image": str(dst).replace("\\", "/"), "original_image": str(src).replace("\\", "/"), "width": w, "height": h, "sha256": sha256(dst), "fruit_type": next(iter(row.get("category_counts") or {"fruit": 1})), "review_quality_grade": row.get("quality_grade"), "source_policy": "reviewed images provide fruit-type priors only; generated samples use true 3D Blender geometry"})
    manifest = OUT / "source_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in output) + ("\n" if output else ""), encoding="utf-8")
    print(json.dumps({"source_count": len(output), "manifest": str(manifest)}, ensure_ascii=False, indent=2))
if __name__ == "__main__": main()
