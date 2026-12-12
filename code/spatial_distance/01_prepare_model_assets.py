#!/usr/bin/env python3
"""Extract fruit-model ZIP assets and write a Blender-importable manifest."""
import argparse
import json
import zipfile
from pathlib import Path

WF = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
MODEL_DIR = Path(r"D:/date/contemporary file/fruit model")
OUT = WF / "model_assets"
SUPPORTED = {".blend", ".fbx", ".obj", ".glb", ".gltf"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    archives = sorted(MODEL_DIR.glob("*.zip"))
    if args.limit:
        archives = archives[:args.limit]
    for archive in archives:
        target = OUT / archive.stem
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        candidates = [p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED]
        if not candidates:
            continue
        # Prefer Blender scene files when available; fall back to generic mesh files.
        candidates.sort(key=lambda p: (0 if p.suffix.lower() == ".blend" else 1 if p.parent.name.lower() == "generic" and p.suffix.lower() in {".fbx", ".obj"} else 2 if p.suffix.lower() in {".fbx", ".obj"} else 3, len(str(p))))
        model = candidates[0]
        category_map = {
            "FruitBowlLemons001": "lemon", "FruitLemons001": "lemon",
            "FruitBowlLimes001": "lime", "FruitLimes001": "lime",
            "FruitBowlMangoes001": "mango", "FruitMangoes001": "mango",
            "FruitBowlOranges001": "orange", "FruitOranges001": "orange",
            "FruitBowlPears001": "pear", "FruitPears001": "pear",
            "FruitCherries001": "cherry", "FruitFigs001": "fig",
            "FruitStrawberries001": "strawberry", "FruitWatermelon001": "watermelon",
            "FruitAppleRedSkin001": "apple", "FruitAppleRedWhole001": "apple",
        }
        category = category_map.get(archive.stem, archive.stem)
        rows.append({"model_id": archive.stem, "category": category, "archive": str(archive).replace("\\", "/"), "model_path": str(model.resolve()).replace("\\", "/"), "format": model.suffix.lower()})
    manifest = OUT / "model_manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    print(json.dumps({"model_count": len(rows), "manifest": str(manifest), "models": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
