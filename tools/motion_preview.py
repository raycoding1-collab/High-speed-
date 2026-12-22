"""Low-resolution motion preview of one shot in a single process (scene kept in memory between frames).

usage: python tools/motion_preview.py --blend scene.blend --out DIR --shot S4 [--step 2] [--res 480x270] [--spp 6]
Frames are written as frame_00001.png ...; existing ones are skipped.  With --step 2 every second frame is rendered
(12 fps); tools/preview_encode.sh doubles them up and adds the sound.
"""
import argparse
import os
import sys
import time

ap = argparse.ArgumentParser(); ap.add_argument("--blend", required=True); ap.add_argument("--out", required=True); ap.add_argument("--shot", required=True)
ap.add_argument("--step", type=int, default=2); ap.add_argument("--res", default="480x270"); ap.add_argument("--spp", type=int, default=6); ap.add_argument("--limit", type=float, default=1e9)
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy  # noqa: E402
from film import cull  # noqa: E402

t0 = time.time(); bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend)); sc = bpy.context.scene; mk = sorted(sc.timeline_markers, key=lambda m: m.frame)
k = [i for i, m in enumerate(mk) if m.name.startswith(a.shot)][0]; f0 = mk[k].frame; f1 = mk[k + 1].frame - 1 if k + 1 < len(mk) else sc.frame_end; W, H = map(int, a.res.split("x"))
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100; sc.cycles.samples = a.spp; sc.cycles.adaptive_min_samples = min(4, a.spp); sc.render.use_persistent_data = True; sc.render.use_motion_blur = False; sc.world.cycles.sampling_method = "MANUAL"; sc.world.cycles.sample_map_resolution = 512; sc.render.use_simplify = True; sc.cycles.texture_limit_render = "2048"; sc.cycles.debug_use_spatial_splits = False; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"
os.makedirs(a.out, exist_ok=True); frames = [f for f in range(f0, f1 + 1) if (f - 1) % a.step == 0 or f == f0]
sc.camera = mk[k].camera; cull.cull(sc, f0, near=60., belt=25., more=list(range(f0, f1 + 1, 12)) + [f1], thin=True)
print(f"[preview] {mk[k].name}: frames {f0}-{f1}, {len(frames)} to do", flush=True)
for f in frames:
    dst = os.path.join(a.out, f"frame_{f:05d}.png")
    if os.path.exists(dst) and os.path.getsize(dst) > 1000: continue
    if time.time() - t0 > a.limit: break
    sc.frame_set(f); sc.camera = mk[k].camera; sc.render.filepath = dst; bpy.ops.render.render(write_still=True)
print(f"[preview] {mk[k].name} done in {time.time() - t0:.0f} s", flush=True)
