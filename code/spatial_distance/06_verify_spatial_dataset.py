#!/usr/bin/env python3
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

BASE = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
DS = BASE / "datasets" / "spatial_v1"
REPORTS = BASE / "reports"
REPORTS.mkdir(exist_ok=True)


def make_preview(rows, out_path, max_items=24):
    rows = rows[:max_items]
    cols = 6
    cell_w, cell_h = 220, 190
    sheet = Image.new("RGB", (cols * cell_w, ((len(rows) + cols - 1) // cols) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        p = Path(r["image"])
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((cell_w, cell_h - 38))
            x = (i % cols) * cell_w + (cell_w - im.width) // 2
            y = (i // cols) * cell_h
            sheet.paste(im, (x, y))
        label = f"{r['image_id']} box={r.get('num_detections_projected')} q={r.get('quality_label_proposal')}"
        draw.text(((i % cols) * cell_w + 4, (i // cols) * cell_h + cell_h - 32), label[:34], fill=(0, 0, 0))
    sheet.save(out_path, quality=92)


def main():
    rows = [json.loads(x) for x in (DS / "annotations.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    issues = []
    qcounts = {}
    total_boxes = 0
    for r in rows:
        img = Path(r["image"])
        lab = Path(r["label_yolo"])
        meta = Path(r["metadata_blender"])
        if not img.exists():
            issues.append({"image_id": r["image_id"], "issue": "missing_image"})
            continue
        if not lab.exists():
            issues.append({"image_id": r["image_id"], "issue": "missing_label"})
            continue
        if not meta.exists():
            issues.append({"image_id": r["image_id"], "issue": "missing_metadata"})
            continue
        with Image.open(img) as im:
            if im.size != (768, 768):
                issues.append({"image_id": r["image_id"], "issue": "bad_size", "size": im.size})
        label_lines = [x for x in lab.read_text(encoding="utf-8").splitlines() if x.strip()]
        total_boxes += len(label_lines)
        src = int(r.get("num_detections_source") or 0)
        proj = int(r.get("num_detections_projected") or 0)
        if proj != len(label_lines):
            issues.append({"image_id": r["image_id"], "issue": "projected_label_mismatch", "projected": proj, "label_lines": len(label_lines)})
        if src and proj < max(1, int(src * 0.7)):
            issues.append({"image_id": r["image_id"], "issue": "many_boxes_lost_by_projection_or_crop", "source": src, "projected": proj})
        q = r.get("quality_label_proposal") or "unknown"
        qcounts[q] = qcounts.get(q, 0) + 1
    preview = REPORTS / "spatial_v1_preview_contact.jpg"
    make_preview(rows, preview)
    report = {
        "generated": len(rows),
        "source_manifest_rows": sum(1 for _ in (DS / "source_manifest.jsonl").open(encoding="utf-8")),
        "rendered_jpg": len(list((DS / "rendered").glob("*.jpg"))),
        "rendered_png": len(list((DS / "rendered").glob("*.png"))),
        "metadata_json": len(list((DS / "metadata").glob("*.json"))),
        "label_files": len(list((DS / "labels_yolo").glob("*.txt"))),
        "total_projected_boxes": total_boxes,
        "quality_proposals": qcounts,
        "issues": issues,
        "preview_contact": str(preview).replace("\\", "/"),
        "not_real_3d": True,
        "source_policy": "A-grade reviewed LocateAnything cases only"
    }
    (REPORTS / "spatial_v1_run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
