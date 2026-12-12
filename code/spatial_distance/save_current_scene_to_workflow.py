# Run inside the already-open Blender GUI: Text Editor > Open > Run Script
# Saves the current Blender scene to a path that Hermes has verified is visible on disk.
import bpy
from pathlib import Path

out = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow/datasets/fruit_search_v3_rotating_camera/gui_current_scene.blend")
out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out))
print(f"SAVED_CURRENT_SCENE_TO: {out}")
