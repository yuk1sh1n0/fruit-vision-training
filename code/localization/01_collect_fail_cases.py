#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从现有 LocateAnything 批处理结果中收集失败样本。
兼容 D:/date/contemporary file/7.14-2 这类目录：fruit_locations_*.json + all_results_summary_*.csv。
"""
import argparse, json, shutil, time
from pathlib import Path

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

def load_json(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)

def find_original_image(image_name, original_dir, source_dir):
    candidates = []
    if image_name:
        candidates += [Path(original_dir)/image_name, Path(source_dir)/image_name]
        stem = Path(image_name).stem
        for ext in IMAGE_EXTS:
            candidates += [Path(original_dir)/(stem+ext), Path(source_dir)/(stem+ext)]
    for c in candidates:
        if c.exists():
            return c
    return None

def box_bad(box, width, height, rules):
    if not box or not width or not height:
        return False
    try:
        x1,y1,x2,y2 = float(box['x1']), float(box['y1']), float(box['x2']), float(box['y2'])
        w,h = x2-x1, y2-y1
        if w <= 0 or h <= 0:
            return True
        area_ratio = (w*h)/(width*height)
        aspect = w/h
        return (area_ratio < rules['min_box_area_ratio'] or area_ratio > rules['max_box_area_ratio'] or aspect < rules['min_aspect_ratio'] or aspect > rules['max_aspect_ratio'] or x1 < 0 or y1 < 0 or x2 > width or y2 > height)
    except Exception:
        return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-dir', required=True)
    ap.add_argument('--original-image-dir', required=True)
    ap.add_argument('--workflow-dir', required=True)
    args = ap.parse_args()

    source_dir = Path(args.source_dir)
    original_dir = Path(args.original_image_dir)
    workflow_dir = Path(args.workflow_dir)
    pending_dir = workflow_dir/'hard_cases'/'pending'
    pending_dir.mkdir(parents=True, exist_ok=True)

    rules = load_json(workflow_dir/'configs'/'failure_rules.json')
    label_map = load_json(workflow_dir/'configs'/'label_map.json')
    known = set(label_map.keys())

    collected = []
    skipped = []
    for result_json in sorted(source_dir.glob(rules.get('known_source_result_pattern', 'fruit_locations_*.json'))):
        data = load_json(result_json)
        image = data.get('image') or (result_json.stem.replace('fruit_locations_', '') + '.jpg')
        image_id = Path(image).stem
        failure_type = []
        reasons = []

        num = int(data.get('num_detections', 0) or 0)
        if rules.get('collect_zero_detection') and num == 0:
            failure_type.append('no_detection')
            reasons.append('num_detections is 0')

        none_counts = data.get('none_box_counts') or {}
        if rules.get('collect_none_box') and sum(int(v or 0) for v in none_counts.values()) > 0:
            failure_type.append('none_box')
            reasons.append(f'none_box_counts={none_counts}')

        cats = set((data.get('category_counts') or {}).keys())
        unknown = sorted([c for c in cats if c not in known])
        if rules.get('collect_unknown_label') and unknown:
            failure_type.append('unknown_label')
            reasons.append('unknown labels: ' + ','.join(unknown))

        size = data.get('image_size') or {}
        width, height = size.get('width'), size.get('height')
        bad_count = 0
        for det in data.get('detections') or []:
            if box_bad(det.get('box'), width, height, rules):
                bad_count += 1
        if rules.get('collect_bad_box') and bad_count:
            failure_type.append('bad_box')
            reasons.append(f'bad_box_count={bad_count}')

        # 严格密集场景和过多框先不自动判错，只留给人工审核；零检测会优先收集。
        if not failure_type:
            skipped.append(image)
            continue

        orig = find_original_image(image, original_dir, source_dir)
        if orig:
            dst_img = pending_dir / orig.name
            if not dst_img.exists():
                shutil.copy2(orig, dst_img)
            image_path = str(dst_img).replace('\\','/')
        else:
            image_path = None
            reasons.append('original image not found; only fail json created')

        fail = {
            'schema_version': '1.0',
            'image_id': image_id,
            'image': image,
            'image_path': image_path,
            'original_image_path': str(orig).replace('\\','/') if orig else None,
            'source_result_json': str(result_json).replace('\\','/'),
            'source_model': data.get('model', 'unknown'),
            'source_profile': data.get('profile'),
            'source_queries': data.get('queries', []),
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'failure_type': failure_type,
            'failure_reason': '; '.join(reasons),
            'image_info': data.get('image_size'),
            'original_prediction_summary': {
                'num_detections': num,
                'category_counts': data.get('category_counts'),
                'raw_box_counts': data.get('raw_box_counts'),
                'none_box_counts': none_counts,
            },
            'status': 'pending_gpt_label'
        }
        out = pending_dir / f'{image_id}.fail.json'
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(fail, f, ensure_ascii=False, indent=2)
        collected.append(image)

    report = {
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source_dir': str(source_dir).replace('\\','/'),
        'original_image_dir': str(original_dir).replace('\\','/'),
        'collected_count': len(collected),
        'collected_images': collected,
        'skipped_count': len(skipped),
        'skipped_images': skipped,
    }
    rep = workflow_dir/'reports'/'collect_fail_cases_report.json'
    with open(rep, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
