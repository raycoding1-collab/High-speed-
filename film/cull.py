"""Drop planted instances the current frame cannot see (each one costs ~8 KB in the renderer, a million = OOM).

Runs in the render process, once per frame: keeps points inside the camera's view (widened, over the whole shutter
time), everything near the camera, and a belt outside the view so shadows falling into frame stay.  Every point carries
a fixed 'id', so the per-plant colour does not change from frame to frame when the list gets shorter.
"""
import math

import numpy as np


def _view(scene, frame, sub):
    scene.frame_set(int(frame), subframe=sub); cam = scene.camera; m = np.array(cam.matrix_world.inverted()); r = scene.render.resolution_x / scene.render.resolution_y; tx = cam.data.sensor_width / 2 / cam.data.lens; return m, tx, tx / r


_FULL = {}                    # object name -> its complete point cloud, so several frames can be rendered in one process


def cull(scene, frame, near=110.0, belt=90.0, widen=1.06, more=(), thin=False, log=print):
    """Edit the point clouds in place (the .blend on disk is untouched).  Returns (before, after).
    more: further frames whose views are kept as well (one list for a whole shot); thin: previews only, fewer small far plants."""
    import bpy
    for k, me in _FULL.items():
        ob = bpy.data.objects[k]; old = ob.data
        if old != me: ob.data = me; bpy.data.meshes.remove(old)
        ob.hide_render = False
    views = [_view(scene, f, sub) for f in ([frame] + list(more)) for sub in ((0.0, .5) if not more else (0.0,))]; scene.frame_set(int(frame)); before = after = 0
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.hide_render or "inst" not in ob.modifiers or not len(ob.data.vertices): continue
        ob.cycles.use_motion_blur = False          # wind sway within a shutter is invisible; the steps cost memory (camera blur stays)
        me = _FULL.setdefault(ob.name, ob.data); n = len(me.vertices); P = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", P); P = P.reshape(-1, 3); W = np.array(ob.matrix_world); Q = P @ W[:3, :3].T + W[:3, 3]; keep = np.zeros(n, bool); dmin = np.full(n, 1e9, np.float32)
        for m, tx, ty in views:
            C = Q @ m[:3, :3].T + m[:3, 3]; d = -C[:, 2]; keep |= (d > -belt) & (np.abs(C[:, 0]) < d.clip(0) * tx * widen + belt) & (np.abs(C[:, 1]) < d.clip(0) * ty * widen + belt); q = (C ** 2).sum(1); keep |= q < near ** 2; dmin = np.minimum(dmin, q)
        if thin and any(k in ob.name for k in ("Grass", "Turf", "grass", "Stubble", "shrub", "Shrub", "reed")): keep &= (dmin < 35. ** 2) | ((dmin < 140. ** 2) & (np.arange(n) % 4 == 0)) | (np.arange(n) % 14 == 0)
        before += n; after += int(keep.sum())
        if keep.all(): continue
        at = {}
        for a in me.attributes:
            if a.name in ("rot", "scl"): b = np.empty(n * 3, np.float32); a.data.foreach_get("vector", b); at[a.name] = ("FLOAT_VECTOR", b.reshape(-1, 3)[keep])
            elif a.name == "id": b = np.empty(n, np.int32); a.data.foreach_get("value", b); at["id"] = ("INT", b[keep])
        if not keep.any(): ob.hide_render = True; continue
        nm = bpy.data.meshes.new(me.name + "_c"); k = int(keep.sum()); nm.vertices.add(k); nm.vertices.foreach_set("co", P[keep].ravel())
        for a, (t, b) in at.items(): nm.attributes.new(a, t, "POINT").data.foreach_set("vector" if t != "INT" else "value", b.ravel())
        nm.update(); ob.data = nm
    log(f"[cull] frame {frame}: {before} -> {after} instances"); return before, after
