#!/usr/bin/env python3
"""Run inside the already-open Blender GUI to generate true 3D fruit labels."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

WF = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
CFG = WF / "configs/workflow_config.json"
OUT = WF / "datasets/fruit_search_v4_3d_models"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--model-manifest", default=str(WF / "model_assets/model_manifest.jsonl"))
    ap.add_argument("--output-dir", default=str(OUT))
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260810)
    ap.add_argument("--scene-id", default="gui_trial_3d")
    ap.add_argument("--max-models", type=int, default=0)
    ap.add_argument("--category-filter", default="", help="Only sample models whose manifest category matches this value.")
    ap.add_argument("--training-start", type=int, default=None, help="First training round number used by training_xyz filenames.")
    ap.add_argument("--filename-mode", choices=["default", "training_xyz"], default="default")
    ap.add_argument("--flat-output", action="store_true", help="Write image and metadata JSON side by side in output-dir.")
    ap.add_argument("--model-max-dim-min", type=float, default=None)
    ap.add_argument("--model-max-dim-max", type=float, default=None)
    ap.add_argument("--target-distance-min", type=float, default=None)
    ap.add_argument("--target-distance-max", type=float, default=None)
    ap.add_argument("--target-x-min", type=float, default=None)
    ap.add_argument("--target-x-max", type=float, default=None)
    ap.add_argument("--target-z-min", type=float, default=None)
    ap.add_argument("--target-z-max", type=float, default=None)
    ap.add_argument("--minimum-camera-distance", type=float, default=None)
    ap.add_argument("--skip-render", action="store_true")
    return ap.parse_args(argv)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def make_principled_mat(name, color, roughness=0.65):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def set_view(cam, yaw_deg, pitch_deg):
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    direction = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
    look_at(cam, cam.location + direction)


def set_orbit_view(cam, cfg, angle_deg):
    center = Vector(cfg["camera"]["orbit_center_m"])
    angle = math.radians(angle_deg)
    radius = float(cfg["camera"]["orbit_radius_m"])
    cam.location = Vector((center.x + math.sin(angle) * radius, center.y + math.cos(angle) * radius, float(cfg["camera"]["orbit_height_m"])))
    look_at(cam, center)


def build_room(cfg):
    sx, sy, sz = cfg["room"]["size_m"]
    floor_mat = make_principled_mat("room_floor", (0.42, 0.43, 0.39), 0.8)
    wall_mat = make_principled_mat("room_wall", (0.72, 0.73, 0.69), 0.85)
    specs = [
        ("floor", (0, 0, -0.015), (sx, sy, 0.03), floor_mat),
        ("north", (0, sy / 2, sz / 2), (sx, 0.03, sz), wall_mat),
        ("south", (0, -sy / 2, sz / 2), (sx, 0.03, sz), wall_mat),
        ("east", (sx / 2, 0, sz / 2), (0.03, sy, sz), wall_mat),
        ("west", (-sx / 2, 0, sz / 2), (0.03, sy, sz), wall_mat),
    ]
    for name, loc, dims, material in specs:
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        obj = bpy.context.object
        obj.name = f"search_room_{name}"
        obj.dimensions = dims
        obj.data.materials.append(material)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)


def import_model(path):
    before = set(bpy.data.objects)
    ext = Path(path).suffix.lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), use_image_search=True)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".blend":
        with bpy.data.libraries.load(str(path), link=False) as (data, out):
            out.objects = data.objects
        for obj in out.objects:
            if obj:
                bpy.context.collection.objects.link(obj)
    else:
        raise RuntimeError(f"Unsupported model: {path}")
    return [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]


def bounds(objs):
    pts = [obj.matrix_world @ Vector(corner) for obj in objs for corner in obj.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def material_summary(objs):
    material_names = []
    texture_paths = []
    for obj in objs:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat:
                continue
            material_names.append(mat.name)
            if mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.bl_idname == "ShaderNodeTexImage" and getattr(node, "image", None):
                        image = node.image
                        if image.filepath:
                            texture_paths.append(bpy.path.abspath(image.filepath))
    return {
        "material_count": len(set(material_names)),
        "materials": sorted(set(material_names))[:20],
        "texture_count": len(set(texture_paths)),
        "texture_paths": sorted(set(texture_paths))[:20],
    }


def select_single_target_meshes(imported):
    # Some vendor .blend assets contain whole fruit plus halves/bowls. Keep one main fruit mesh.
    candidates = []
    for obj in imported:
        name = obj.name.lower()
        if any(token in name for token in ("half", "bowl", "slice", "cut", "wood", "stem")):
            obj.hide_render = True
            obj.hide_viewport = True
            continue
        candidates.append(obj)
    if not candidates:
        candidates = imported
    if len(candidates) > 1:
        keep = max(candidates, key=lambda obj: (obj.dimensions.x * obj.dimensions.y * obj.dimensions.z))
        for obj in candidates:
            if obj != keep:
                obj.hide_render = True
                obj.hide_viewport = True
        candidates = [keep]
    return candidates


def place_models(cfg, models, rnd, args):
    out = []
    count = 1 if args.max_models == 1 else rnd.randint(*cfg["room"]["fruits_per_scene"])
    if args.max_models > 0:
        count = min(count, args.max_models)
    picked = [models[rnd.randrange(len(models))] for _ in range(count)]
    centers = []
    for idx, rec in enumerate(picked):
        imported = import_model(rec["model_path"])
        imported = [obj for obj in imported if obj.name not in {"Camera", "Light"}]
        imported = select_single_target_meshes(imported)
        if not imported:
            raise RuntimeError(f"No mesh imported from {rec['model_path']}")
        materials = material_summary(imported)
        lo, hi = bounds(imported)
        raw_dim = max(hi - lo)
        target_dim = rnd.uniform(*cfg["room"]["model_max_dimension_m"])
        scale = target_dim / raw_dim
        for obj in imported:
            obj.scale *= scale
        bpy.context.view_layer.update()
        lo, hi = bounds(imported)
        geom_center = (lo + hi) / 2
        geom_dims = hi - lo

        if cfg["camera"].get("mode") == "single_target_wide":
            target_dist = rnd.uniform(*cfg["room"]["single_target_distance_m"])
            target_x = rnd.uniform(*cfg["room"]["single_target_x_m"])
            target_z = rnd.uniform(*cfg["room"]["single_target_z_m"])
            candidate = Vector((target_x, target_dist, target_z))
            pos = candidate
        else:
            pos = None
            for _ in range(100):
                angle = rnd.uniform(0, 360)
                dist = rnd.uniform(*cfg["room"].get("fruit_distance_m", [0.75, 1.35]))
                z = rnd.uniform(*cfg["room"].get("fruit_height_m", [0.35, 1.75]))
                candidate = Vector((math.sin(math.radians(angle)) * dist, math.cos(math.radians(angle)) * dist, z))
                if all((candidate - c).length >= cfg["room"].get("minimum_center_separation_m", 0.22) for c in centers):
                    pos = candidate
                    break
            if pos is None:
                pos = candidate
        centers.append(pos)

        root = bpy.data.objects.new(f"fruit_model_{idx:03d}_{rec['category']}", None)
        bpy.context.collection.objects.link(root)
        root.location = pos - geom_center
        root.rotation_euler = (rnd.uniform(0, math.pi), rnd.uniform(0, math.pi), rnd.uniform(0, math.tau))
        root["fruit_id"] = idx
        root["category"] = rec["category"]
        root["model_id"] = rec["model_id"]
        root["model_path"] = rec["model_path"]
        for obj in imported:
            obj.parent = root
        bpy.context.view_layer.update()

        lo, hi = bounds(imported)
        world_center = (lo + hi) / 2
        out.append({
            "fruit_id": idx,
            "category": rec["category"],
            "model_id": rec["model_id"],
            "archive": rec.get("archive"),
            "model_path": rec["model_path"],
            "material_summary": materials,
            "object": root,
            "world_position_m": [float(x) for x in root.location],
            "model_center_world_m": [float(world_center.x), float(world_center.y), float(world_center.z)],
            "dimensions_m": [float(x) for x in geom_dims],
            "distance_to_camera_m": float((world_center - Vector(cfg["camera"].get("orbit_center_m", cfg["camera"].get("fixed_location_m", [0.0, 0.0, 1.05])))).length),
        })
    return out


def annotate(scene, cam, items, min_bbox_px):
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    rows = []
    for item in items:
        mesh_objs = [obj for obj in item["object"].children_recursive if obj.type == "MESH"]
        pts = [world_to_camera_view(scene, cam, obj.matrix_world @ Vector(corner)) for obj in mesh_objs for corner in obj.bound_box]
        xs = [p.x * width for p in pts]
        ys = [(1 - p.y) * height for p in pts]
        zs = [p.z for p in pts]
        x1, x2 = max(0.0, min(xs)), min(float(width), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(height), max(ys))
        box_w, box_h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        area = box_w * box_h
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        cam_co = cam.matrix_world.inverted() @ Vector(item["model_center_world_m"])
        sane_box = area <= (width * height * 0.60) and 0 <= center_x <= width and 0 <= center_y <= height
        row = {k: v for k, v in item.items() if k != "object"}
        row["distance_to_camera_m"] = float((Vector(item["model_center_world_m"]) - cam.location).length)
        row.update({
            "visible": bool(sane_box and cam_co.z < 0 and max(zs) >= 0 and box_w >= min_bbox_px and box_h >= min_bbox_px and x2 > 0 and y2 > 0 and x1 < width and y1 < height),
            "visible_bbox_area_px": float(area),
            "camera_position_m": [float(cam_co.x), float(-cam_co.y), float(-cam_co.z)],
            "bbox_xyxy_px": [float(x1), float(y1), float(x2), float(y2)],
            "projected_center_px": [float(center_x), float(center_y)],
        })
        row["locate_label"] = {"category": row["category"], "bbox_xyxy_px": row["bbox_xyxy_px"]} if row["visible"] else None
        rows.append(row)
    return rows


def direction_to_yaw_pitch(cam, target):
    delta = Vector(target) - cam.location
    yaw = math.degrees(math.atan2(delta.x, delta.y)) % 360
    pitch = math.degrees(math.atan2(delta.z, math.sqrt(delta.x * delta.x + delta.y * delta.y)))
    return yaw, max(-35.0, min(35.0, pitch))


def rank_views(scene, cam, items, cfg):
    candidates = [(float(y), float(p)) for y in cfg["camera"]["yaw_degrees"] for p in cfg["camera"]["pitch_degrees"]]
    centers = [Vector(item["model_center_world_m"]) for item in items]
    if centers:
        cluster = sum(centers, Vector((0, 0, 0))) / len(centers)
        direct_targets = centers + [cluster]
        for target in direct_targets:
            yaw, pitch = direction_to_yaw_pitch(cam, target)
            candidates.extend([(yaw, pitch), (yaw, pitch - 8), (yaw, pitch + 8)])
    # Remove near-duplicates after adding target-centered candidates.
    deduped = []
    seen = set()
    for yaw, pitch in candidates:
        key = (round(yaw, 1), round(pitch, 1))
        if key not in seen:
            seen.add(key)
            deduped.append((yaw, pitch))

    ranked = []
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    for yaw, pitch in deduped:
        set_view(cam, yaw, pitch)
        bpy.context.view_layer.update()
        anns = annotate(scene, cam, items, cfg["labels"]["minimum_visible_bbox_px"])
        visible = [ann for ann in anns if ann["visible"]]
        area = sum(ann["visible_bbox_area_px"] for ann in visible)
        center_penalty = 0.0
        edge_penalty = 0.0
        for ann in visible:
            cx, cy = ann["projected_center_px"]
            center_penalty += abs(cx - width / 2) / width + abs(cy - height / 2) / height
            x1, y1, x2, y2 = ann["bbox_xyxy_px"]
            edge_penalty += int(x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2)
        ranked.append((len(visible), -center_penalty, area, -edge_penalty, yaw, pitch))
    ranked.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
    return [(yaw, pitch) for _, _, _, _, yaw, pitch in ranked]


def main():
    args = parse_args()
    cfg = read_json(args.config)
    if args.model_max_dim_min is not None or args.model_max_dim_max is not None:
        lo, hi = cfg["room"]["model_max_dimension_m"]
        cfg["room"]["model_max_dimension_m"] = [
            float(args.model_max_dim_min if args.model_max_dim_min is not None else lo),
            float(args.model_max_dim_max if args.model_max_dim_max is not None else hi),
        ]
    if args.target_distance_min is not None or args.target_distance_max is not None:
        lo, hi = cfg["room"]["single_target_distance_m"]
        cfg["room"]["single_target_distance_m"] = [
            float(args.target_distance_min if args.target_distance_min is not None else lo),
            float(args.target_distance_max if args.target_distance_max is not None else hi),
        ]
    if args.target_x_min is not None or args.target_x_max is not None:
        lo, hi = cfg["room"]["single_target_x_m"]
        cfg["room"]["single_target_x_m"] = [
            float(args.target_x_min if args.target_x_min is not None else lo),
            float(args.target_x_max if args.target_x_max is not None else hi),
        ]
    if args.target_z_min is not None or args.target_z_max is not None:
        lo, hi = cfg["room"]["single_target_z_m"]
        cfg["room"]["single_target_z_m"] = [
            float(args.target_z_min if args.target_z_min is not None else lo),
            float(args.target_z_max if args.target_z_max is not None else hi),
        ]
    if args.minimum_camera_distance is not None:
        cfg["room"]["minimum_camera_to_fruit_distance_m"] = float(args.minimum_camera_distance)
    models = [json.loads(line) for line in Path(args.model_manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.category_filter:
        wanted = args.category_filter.strip().lower()
        models = [rec for rec in models if str(rec.get("category", "")).lower() == wanted or wanted in str(rec.get("model_id", "")).lower()]
    if not models:
        raise RuntimeError(f"No 3D models found in {args.model_manifest} for category_filter={args.category_filter!r}")

    rnd = random.Random(args.seed)
    clear_scene()
    scene = bpy.context.scene
    try:
        scene.render.engine = cfg["render"]["engine"]
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = cfg["camera"]["resolution_x"]
    scene.render.resolution_y = cfg["camera"]["resolution_y"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    build_room(cfg)

    if cfg["camera"].get("mode") == "orbit_scan":
        orbit_center = Vector(cfg["camera"]["orbit_center_m"])
        angle = math.radians(cfg["camera"].get("orbit_angles_degrees", [0])[0])
        first_location = Vector((orbit_center.x + math.sin(angle) * cfg["camera"]["orbit_radius_m"], orbit_center.y + math.cos(angle) * cfg["camera"]["orbit_radius_m"], cfg["camera"]["orbit_height_m"]))
    else:
        first_location = cfg["camera"].get("fixed_location_m", [0.0, 0.0, 1.05])
    bpy.ops.object.camera_add(location=first_location)
    cam = bpy.context.object
    cam.name = "orbit_scan_3d_xyz_camera" if cfg["camera"].get("mode") == "orbit_scan" else "fixed_3d_xyz_camera"
    cam.data.lens = cfg["camera"]["focal_length_mm"]
    cam.data.sensor_width = cfg["camera"]["sensor_width_mm"]
    cam.data.sensor_height = cfg["camera"]["sensor_height_mm"]
    if cfg["camera"].get("mode") == "single_target_wide":
        look_at(cam, cfg["camera"].get("look_at_m", [0.0, 1.0, 1.05]))
    scene.camera = cam

    bpy.ops.object.light_add(type="AREA", location=(0, 0, 2.05))
    light = bpy.context.object
    light.data.energy = cfg["render"]["light_energy"]
    light.data.size = 2.0

    items = place_models(cfg, models, rnd, args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.flat_output:
        rgb_dir = out_dir
        meta_dir = out_dir
    else:
        rgb_dir = out_dir / "rgb"
        meta_dir = out_dir / "metadata"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

    if cfg["camera"].get("mode") == "orbit_scan":
        pairs = [("orbit", float(angle)) for angle in cfg["camera"].get("orbit_angles_degrees", [])]
    elif cfg["camera"].get("mode") == "single_target_wide":
        pairs = [("single", 0.0, 0.0)]
    elif args.skip_render:
        pairs = [("fixed", 0.0, 0.0)]
    else:
        pairs = [("fixed", yaw, pitch) for yaw, pitch in rank_views(scene, cam, items, cfg)]

    records = []
    for i, pair in enumerate(pairs[:args.frames]):
        if pair[0] == "orbit":
            angle = pair[1]
            set_orbit_view(cam, cfg, angle)
            yaw, pitch = angle, 0.0
        else:
            yaw, pitch = pair[1], pair[2]
            set_view(cam, yaw, pitch)
        bpy.context.view_layer.update()
        anns = annotate(scene, cam, items, cfg["labels"]["minimum_visible_bbox_px"])
        yaw_tag = f"{yaw:06.1f}".replace(".", "p")
        pitch_tag = f"{pitch:+05.1f}".replace(".", "p")
        if args.filename_mode == "training_xyz" and anns:
            round_no = (args.training_start if args.training_start is not None else 0) + i
            x, y, z = anns[0]["model_center_world_m"]
            coord_tag = f"x{x:+.3f}_y{y:+.3f}_z{z:+.3f}".replace("+", "p").replace("-", "m").replace(".", "p")
            frame_id = f"training_{round_no:03d}_{coord_tag}"
        else:
            frame_id = f"{args.scene_id}_{i:03d}_yaw{yaw_tag}_pitch{pitch_tag}"
        rgb_path = rgb_dir / f"{frame_id}.png"
        meta_path = meta_dir / f"{frame_id}.json"

        if not args.skip_render:
            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)
        record = {
            "schema_version": "4.0",
            "task": "random_3d_fruit_model_xyz_search",
            "seed": args.seed,
            "scene_id": args.scene_id,
            "frame_id": frame_id,
            "rgb": str(rgb_path.resolve()).replace("\\", "/"),
            "metadata": str(meta_path.resolve()).replace("\\", "/"),
            "camera": {
                "mode": cfg["camera"].get("mode", "fixed"),
                "world_position_m": [float(x) for x in cam.location],
                "focal_length_mm": float(cam.data.lens),
                "sensor_width_mm": float(cam.data.sensor_width),
                "sensor_height_mm": float(cam.data.sensor_height),
                "yaw_deg": yaw,
                "pitch_deg": pitch,
                "orbit_angle_deg": float(pair[1]) if pair[0] == "orbit" else None,
                "rotation_euler_rad": [float(x) for x in cam.rotation_euler],
            },
            "constraints": {
                "true_3d_models": True,
                "minimum_camera_to_fruit_distance_m": cfg["room"]["minimum_camera_to_fruit_distance_m"],
                "all_distances_satisfy_minimum": all(f["distance_to_camera_m"] >= cfg["room"]["minimum_camera_to_fruit_distance_m"] for f in anns),
            },
            "fruits": anns,
            "visible_fruit_count": sum(1 for f in anns if f["visible"]),
            "visible_bbox_area_total_px": float(sum(f["visible_bbox_area_px"] for f in anns if f["visible"])),
            "locate_detections": [f["locate_label"] for f in anns if f["visible"]],
        }
        meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)
        print(json.dumps({"rendered": frame_id, "fruit_count": len(anns), "visible": record["visible_fruit_count"], "rgb": str(rgb_path)}, ensure_ascii=False), flush=True)

    (out_dir / "annotations.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8")
    blend_path = out_dir / f"{args.scene_id}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(json.dumps({"generated": len(records), "annotations": str(out_dir / 'annotations.jsonl'), "blend": str(blend_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
