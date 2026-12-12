from pathlib import Path
import csv, json, re, shutil, time
from PIL import Image

WORKFLOW = Path(r'D:/date/contemporary file/locateanything_pro_workflow')
SRC_ROOT = WORKFLOW / 'hard_cases' / '_vision_resized'
PHOTO_DIR = SRC_ROOT / 'real_photo_100'
GPT_DIR = WORKFLOW / 'hard_cases' / 'gpt_labeled'
ARCHIVE = GPT_DIR / ('_archive_before_resync_' + time.strftime('%Y%m%d_%H%M%S'))
REPORT = WORKFLOW / 'reports' / 'resync_gpt_labels_from_vision_resized_report.json'
REPORT.parent.mkdir(parents=True, exist_ok=True)
GPT_DIR.mkdir(parents=True, exist_ok=True)

Q_LABELS = {
    1:'apple', 2:'apple', 3:'orange', 4:'orange', 5:'pear', 6:'peach', 7:'plum', 8:'apricot', 9:'cherry',
    10:'grape', 11:'strawberry', 12:'blueberry', 13:'raspberry', 14:'blackberry', 15:'mango', 16:'banana',
    17:'pineapple', 18:'watermelon', 19:'melon', 20:'kiwi', 21:'pomegranate', 22:'fig', 23:'avocado',
    24:'papaya', 25:'dragon fruit', 26:'persimmon', 27:'lychee', 28:'longan', 29:'guava', 30:'lemon'
}
ZH = {
 'apple':'苹果','orange':'橙子/柑橘','pear':'梨','peach':'桃子','plum':'李子','apricot':'杏','cherry':'樱桃',
 'grape':'葡萄','strawberry':'草莓','blueberry':'蓝莓','raspberry':'覆盆子','blackberry':'黑莓','mango':'芒果',
 'banana':'香蕉','pineapple':'菠萝','watermelon':'西瓜','melon':'甜瓜','kiwi':'猕猴桃','pomegranate':'石榴',
 'fig':'无花果','avocado':'牛油果','papaya':'木瓜','dragon fruit':'火龙果','persimmon':'柿子','lychee':'荔枝',
 'longan':'龙眼','guava':'番石榴','lemon':'柠檬','fruit':'水果'
}
DENSE = {'grape','blueberry','strawberry','raspberry','blackberry','cherry'}
OLD_HINT = {'000003':'tomato','000008':'blueberry','000013':'apple','000016':'tomato','000018':'pear','000020':'fruit','000028':'apple'}

# the 29 old kept real photos after reindex were mostly orchard/tree/fruit pile; use broad labels by visual/source history.
OLD_REAL_HINTS = {
    'real_0001':'orange','real_0002':'pear','real_0003':'orange','real_0004':'orange','real_0005':'pear','real_0006':'orange',
    'real_0007':'orange','real_0008':'orange','real_0009':'orange','real_0010':'orange','real_0011':'orange','real_0012':'pear',
    'real_0013':'orange','real_0014':'pear','real_0015':'orange','real_0016':'pear','real_0017':'orange','real_0018':'pear',
    'real_0019':'orange','real_0020':'orange','real_0021':'orange','real_0022':'orange','real_0023':'orange','real_0024':'orange',
    'real_0025':'orange','real_0026':'orange','real_0027':'orange','real_0028':'orange','real_0029':'orange'
}

def aliases(label):
    z=ZH.get(label,label)
    forms=[label, z]
    if label == 'dragon fruit': forms += ['pitaya','dragon fruit on cactus']
    elif label in {'watermelon','melon'}: forms += [f'{label} in field', f'harvested {label}']
    elif label in {'strawberry','blueberry','raspberry','blackberry'}: forms += [f'{label}s on plant', f'{label} farm']
    elif label == 'grape': forms += ['grapes on vine','grape cluster']
    elif label == 'banana': forms += ['banana bunch','banana plantation']
    else: forms += [f'{label}s on tree', f'{label} orchard']
    return list(dict.fromkeys(forms))

def queries(label):
    if label == 'fruit': return ['visible fruit','orchard fruit','harvested fruit']
    if label in {'watermelon','melon'}: return [label, f'{label} in field']
    if label in {'strawberry','blueberry','raspberry','blackberry'}: return [label, f'{label}s on plant']
    if label == 'grape': return ['grape', 'grapes on vine']
    if label == 'banana': return ['banana', 'banana bunch']
    if label == 'pineapple': return ['pineapple', 'pineapple on plant']
    return [label, f'visible {label}s on tree']

def infer_label_for_real(image_name):
    image_id=Path(image_name).stem
    if image_id in OLD_REAL_HINTS:
        return OLD_REAL_HINTS[image_id], 'old curated kept real photo visual/source hint'
    manifest = PHOTO_DIR / 'merge_reindex_manifest.csv'
    if manifest.exists():
        with open(manifest, encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                if r.get('new_file') == image_name:
                    old = r.get('old_path','')
                    m = re.search(r'_new_search_tmp[\\/]+q(\d+)', old)
                    if m:
                        return Q_LABELS.get(int(m.group(1)), 'fruit'), 'merge_reindex_manifest qXX source keyword'
    return 'fruit', 'current curated real photo; exact class unknown'

def image_info(path):
    with Image.open(path) as im: return im.size

old_files = [p for p in GPT_DIR.iterdir() if p.is_file() and (p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'} or p.name.endswith('.gpt.json'))]
if old_files:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for p in old_files: shutil.move(str(p), str(ARCHIVE / p.name))
else:
    ARCHIVE = None

images=[]
for p in sorted(SRC_ROOT.iterdir()):
    if p.is_file() and re.match(r'\d{6}\.jpe?g$', p.name, re.I): images.append(p)
for p in sorted(PHOTO_DIR.glob('real_*.jpg')): images.append(p)

made=[]
for img in images:
    image_id=img.stem
    # Only reuse old GPT for original numbered hard-cases. Do NOT reuse real_* because they were renumbered.
    old_gpt = (ARCHIVE / f'{image_id}.gpt.json') if (ARCHIVE and re.match(r'\d{6}$', image_id)) else None
    gpt=None
    if old_gpt and old_gpt.exists():
        try:
            gpt=json.loads(old_gpt.read_text(encoding='utf-8'))
            gpt['image']=img.name; gpt['source_image_current']=str(img)
            gpt['notes']=(gpt.get('notes','')+' | resynced from current _vision_resized materials').strip()
        except Exception: gpt=None
    if gpt is None:
        if image_id in OLD_HINT:
            label=OLD_HINT[image_id]; source_note='manual old hard-case filename hint'
        elif img.parent == PHOTO_DIR:
            label, source_note = infer_label_for_real(img.name)
        else:
            label='fruit'; source_note='unknown material image'
        w,h=image_info(img)
        objs=[] if label=='fruit' else [{
            'object_id':'obj_001','zh_name':ZH.get(label,label),'en_name':label,'canonical_label':label,
            'aliases':aliases(label),'is_target_object':True,
            'visual_description':f'real farm/orchard/harvest photo likely containing visible {label}; verify visually before A-grade use',
            'rough_location':'multiple / unknown','count_estimate':'multiple visible fruits; count requires LocateAnything and human review' if label in DENSE else 'one or more visible fruits; count requires LocateAnything and human review',
            'confidence':0.70 if label!='fruit' else 0.45,'need_human_review':True}]
        gpt={'schema_version':'1.0','image_id':image_id,'image':img.name,
             'gpt_model':'bootstrap_from_current_materials_and_source_manifest; not human verified',
             'created_at':time.strftime('%Y-%m-%d %H:%M:%S'),
             'annotation_granularity':'single individual object; grapes/berries also counted per berry when feasible',
             'image_quality':{'blur':'unknown','occlusion':'medium','lighting':'unknown','background_complexity':'high','width':w,'height':h},
             'objects':objs,'locateanything_queries':queries(label),'caption':f'Current workflow material image likely showing {label} in a real farm/orchard/harvest context.',
             'training_value':'medium' if label!='fruit' else 'review_only','recommended_action':'run_locate_refine' if label!='fruit' else 'review_or_run_generic_refine',
             'source_note':source_note,'source_image_current':str(img)}
    shutil.copy2(img, GPT_DIR / img.name)
    (GPT_DIR / f'{image_id}.gpt.json').write_text(json.dumps(gpt, ensure_ascii=False, indent=2), encoding='utf-8')
    made.append({'image_id':image_id,'image':img.name,'queries':gpt.get('locateanything_queries',[]),'objects':[o.get('canonical_label') for o in gpt.get('objects',[])]})

report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'source_root':str(SRC_ROOT),'gpt_dir':str(GPT_DIR),'archived_old_dir':str(ARCHIVE) if ARCHIVE else None,'count':len(made),'items':made}
REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'count':len(made),'gpt_dir':str(GPT_DIR),'archive':str(ARCHIVE) if ARCHIVE else None,'report':str(REPORT)}, ensure_ascii=False, indent=2))
