"""Build the complete film scene into one .blend (run with the bpy module or Blender's python).

usage: python -m film.build --assets ASSETS --out scene.blend [--quality preview|final] [--no-veg]
"""
import argparse
import math
import os
import sys
import time

import bpy
import numpy as np

from . import alignment as A
from . import bl, infra, shots as SH, specs as S, train as TR, world as W
from . import materials as M

PADDY_PATH = [None]
QUALITY = {
    "preview": dict(res=(640, 360), samples=16, veg_scale=0.6),
    "still": dict(res=(1920, 1080), samples=96, veg_scale=1.0),
    "final": dict(res=(1920, 1080), samples=48, veg_scale=1.0),         # measured: ~5.7 min/frame on a 4-core runner
    "final4k": dict(res=(3840, 2160), samples=96, veg_scale=1.0),
}


def log(*a):
    print("[build]", *a, flush=True)


def tex_paths(assets):
    t = os.path.join(assets, "tex")
    def p(aid):
        return dict(diff=f"{t}/{aid}/{aid}_diff_2k.jpg", rough=f"{t}/{aid}/{aid}_rough_2k.jpg", nor=f"{t}/{aid}/{aid}_nor_gl_2k.png")
    return dict(concrete=p("concrete_wall_008"), slab=p("precast_concrete_wall"), rock=p("rock_face_03"), cliff=p("marble_cliff_02"),
                forest=p("forest_ground_04"), grass=p("sparse_grass"), mud=p("brown_mud_02"), gravel=p("gravel_floor_02"),
                aerial=p("aerial_grass_rock"))


# ------------------------------------------------------------------ train kinematics
def train_pose(res, s_head, t):
    """World matrices for bogies, cars, wheel angles at head chainage s_head (time t for sway phases)."""
    off = A.track_offset()
    out = {}
    piv = {}
    for bo, ci, along in res["bogies"]:
        O, T, N, U = A.frame(np.array([s_head - along]), off)
        out[bo.name] = (O[0], T[0], N[0], U[0])
        piv.setdefault(ci, []).append((along, O[0], U[0]))
    for car in res["cars"]:
        ci = int(car.name[3:])
        (a1, p1, u1), (a2, p2, u2) = sorted(piv[ci], key=lambda q: q[0])
        P = 0.5 * (p1 + p2)
        T = p1 - p2; T /= np.linalg.norm(T)
        U = 0.5 * (u1 + u2); U -= T * np.dot(U, T); U /= np.linalg.norm(U)
        N = np.cross(U, T)
        # secondary-suspension motion: lateral sway, roll, bounce (mm / tenths of a degree), car-specific phases
        ph = ci * 1.7
        lat = 0.006 * math.sin(2 * math.pi * 1.05 * t + ph) + 0.003 * math.sin(2 * math.pi * 2.7 * t + 2 * ph)
        bounce = 0.004 * math.sin(2 * math.pi * 1.4 * t + 0.5 * ph) + 0.0015 * math.sin(2 * math.pi * 6.1 * t + ph)
        roll = math.radians(0.12) * math.sin(2 * math.pi * 0.9 * t + ph)
        P = P + N * lat + U * (bounce + 0.0)
        c, s_ = math.cos(roll), math.sin(roll)
        N2 = N * c + U * s_; U2 = -N * s_ + U * c
        if car.get("rev"):
            T, N2 = -T, -N2
        out[car.name] = (P, T, N2, U2)
    out["_wheel_angle"] = (s_head - 0.0) / (S.WHEEL_DIAMETER / 2)
    return out


def _mat(P, T, N, U):
    from mathutils import Matrix
    return Matrix(((T[0], N[0], U[0], P[0]), (T[1], N[1], U[1], P[1]), (T[2], N[2], U[2], P[2]), (0, 0, 0, 1)))


def key_object_matrix(ob, M, frame):
    ob.matrix_world = M
    ob.keyframe_insert("location", frame=frame)
    ob.keyframe_insert("rotation_euler", frame=frame)


def animate(scene, res, ocs, shots):
    tl = SH.timeline(shots)
    scene.frame_start = 1; scene.frame_end = tl[-1][2]
    scene.render.fps = SH.FPS
    panto = [p for p in res["pantos"] if p["raised"]][0]
    panto_along = [c for c in res["layout"] if c["index"] == panto["car"]][0]["centre"]
    frames, poses, sheads = [], [], []
    for sh, f0, f1 in tl:
        for f in range(f0, f1 + 1):
            for sub in (0.0, 0.5):
                t = sh.sim((f - f0 + sub) / SH.FPS)
                s_head = sh.s_head(t)
                frames.append(f + sub); sheads.append(s_head)
                poses.append(train_pose(res, s_head, t))
    frames = np.array(frames, np.float32)
    for ob in res["cars"] + [b for b, _, _ in res["bogies"]]:
        mats = np.array([np.array(_mat(*p[ob.name])) for p in poses])
        bl.set_matrix_keys(ob, frames, mats)
    ang = np.array([p["_wheel_angle"] for p in poses])
    for w in res["wheelsets"]:
        w.rotation_mode = "XYZ"
        bl.set_keys(w, "rotation_euler", 1, frames, ang)
    sp = np.array(sheads) - panto_along
    for wob in ocs["contact"] + ocs["messenger"]:
        md = wob.modifiers["uplift"]
        bl.modifier_input(md, "Amplitude").value = 0.12 if wob in ocs["contact"] else 0.05
        inp = bl.modifier_input(md, "Panto S")
        bl.set_keys(wob, inp.path_from_id("value"), 0, frames, sp)


def key_grass_wake(shots):
    """Feed the train head/tail chainage to the vegetation scatter (slipstream tilt) for every frame."""
    frames, heads = [], []
    for sh, f0, f1 in SH.timeline(shots):
        for f in range(f0, f1 + 1):
            for sub in (0.0, 0.5):
                frames.append(f + sub); heads.append(sh.s_head(sh.sim((f - f0 + sub) / SH.FPS)))
    frames = np.array(frames, np.float32); heads = np.array(heads)
    for name, amp in (("VegCuttingGrass", 0.9), ("VegHillShrubs", 0.25), ("VegPaddyGrass", 0.0)):
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        md = ob.modifiers["scatter"]
        bl.modifier_input(md, "Wake").value = amp
        bl.modifier_input(md, "Track Off").value = A.track_offset()
        bl.set_keys(ob, bl.modifier_input(md, "Head S").path_from_id("value"), 0, frames, heads)
        bl.set_keys(ob, bl.modifier_input(md, "Tail S").path_from_id("value"), 0, frames, heads - S.TRAIN_LENGTH)


def eight_bit_textures(texdir):
    """(v3) 16-bit PNG textures (normal / roughness / displacement maps, leaf cards) are held as 32-bit float in
    Blender and again in the render: 93 images = 2.3 GB + the render copy. 8 bits are plenty for these at 1080p/4K.
    The HDR sky stays float. Converted copies go to texdir/8bit and the images are re-pointed before packing."""
    from PIL import Image
    out_dir = os.path.join(texdir, "8bit"); os.makedirs(out_dir, exist_ok=True)
    n, saved = 0, 0
    for im in list(bpy.data.images):
        if im.source != "FILE" or not im.filepath:
            continue
        src = bpy.path.abspath(im.filepath, library=im.library)
        if not src.lower().endswith(".png") or not os.path.exists(src):
            continue
        try:
            if not im.is_float:
                continue
            with Image.open(src) as pim:
                if pim.mode.startswith("I"):
                    arr = np.asarray(pim, dtype=np.uint32)
                    out = Image.fromarray((arr >> 8).astype(np.uint8), "L")
                else:
                    out = pim.convert(pim.mode if pim.mode in ("RGB", "RGBA", "L", "LA") else "RGBA")
                dst = os.path.join(out_dir, os.path.basename(src))
                out.save(dst)
            w, h = im.size
            im.filepath = dst
            im.reload()
            n += 1; saved += w * h * 12
        except Exception as e:                       # keep the original on any problem
            print("[build]   8-bit conversion skipped", im.name, e, flush=True)
    return f"{n} images, ~{saved / 1e9:.2f} GB less per copy"


def _fcurves(action):
    try:
        return list(action.fcurves)
    except AttributeError:
        out = []
        for layer in action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    out.extend(cb.fcurves)
        return out


# exposure per shot (stops), like a camera operator opening up for shots inside the shaded cutting
SKY_SUN = (0.6383, 7.27)                       # table_mountain_2_puresky: sun disc u, elevation (measured at 8k)
# per-shot sun azimuth (compass deg): view azimuth -/+ 35-55 deg -> three-quarter back light (others: 260.3)
SUN_AZ = {"S1": 240.0, "S2": 231.9, "S4": 96.0, "S8": 100.0}   # S3 tested both ways: lit from the north the massif forest turned whitish   # tested: back light washes the long lenses out
# through km of haze (S4/S8) and whitens the far massif (S3): those get side-back / side light, S8 keeps the real sun
SUN_LIFT = {"S1": 3., "S2": 2., "S3": 3., "S4": 3., "S8": 3., "S9": 3.}
SHOT_EXPOSURE = {"S1": 0.3, "S2": 0.4, "S3": 0.4, "S4": -0.1, "S5": 0.4, "S6": -1.9, "S7": 0.4, "S8": -0.15, "S9": -0.25, "SX": 0.45}   # v3 look pass: S5 console crush, SX readable ending   # S9: fully sunlit top-down view (+0.6 bleached the grass to sand)


def key_shutter(scene, shots, t_fast=1.0 / 2000.0):
    """Shutter across the speed ramps, like a high-speed camera: 180 deg (1/48 s) at real time, easing to a
    1/2000 s exposure at the slowest playback, so slow-motion frames are razor sharp (train blur 111 m/s x 1/2000 s
    = 5.6 cm instead of 2.3 m).  Exposure interpolates logarithmically with the playback speed; the shutter value
    is in screen frames: frac = exposure x 24 / playback speed."""
    frames, vals = [], []
    for sh, f0, f1 in SH.timeline(shots):
        for f in range(f0, f1 + 1):
            sp = sh.speed(sh.sim((f - f0) / SH.FPS)) if sh.ramp else 1.0
            if sh.ramp:
                lo = sh.ramp[2]
                w = float(np.clip((sp - lo) / (1.0 - lo), 0.0, 1.0))
                expo = math.exp(w * math.log(1.0 / 48.0) + (1 - w) * math.log(t_fast))
                frac = min(0.5, expo * SH.FPS / max(sp, 1e-3))
            else:
                frac = 0.5
            frames.append(f); vals.append(frac)
    for f, v in zip(frames, vals):
        scene.render.motion_blur_shutter = v
        scene.render.keyframe_insert("motion_blur_shutter", frame=f)
    scene.render.motion_blur_shutter = 0.5
    log("  shutter keyed: min", round(min(vals), 3), "frames")


# camera white balance per shot, like a DP setting the camera for the light it shoots in: the cutting shots lie
# in shade lit by the blue morning sky (~8000 K), so they are balanced for shade instead of rendering cold navy
SHOT_WB = {"S7": 7000.0, "S9": 6500.0, "SX": 6800.0}


def key_shot_exposure(scene, shots):
    scene.view_settings.use_white_balance = True
    for sh, f0, f1 in SH.timeline(shots):
        scene.view_settings.exposure = SHOT_EXPOSURE.get(sh.name[:2], 0.0)
        scene.view_settings.keyframe_insert("exposure", frame=f0)
        scene.view_settings.white_balance_temperature = SHOT_WB.get(sh.name[:2], 6500.0)
        scene.view_settings.keyframe_insert("white_balance_temperature", frame=f0)
    s7 = [(sh, f0, f1) for sh, f0, f1 in SH.timeline(shots) if sh.name.startswith("S7")]
    if s7:
        sh, f0, f1 = s7[0]
        for f in range(f0, f1 + 1):
            t = sh.sim((f - f0) / SH.FPS)
            w = min(max((t - 2.55) / 0.35, 0.0), 1.0); w = w * w * (3 - 2 * w)
            scene.view_settings.exposure = SHOT_EXPOSURE["S7"] + 1.5 * w
            scene.view_settings.keyframe_insert("exposure", frame=f)
    # the finale fades to black over its last 1.25 s (per-frame keys, so CONSTANT interpolation is fine)
    sx = [(sh, f0, f1) for sh, f0, f1 in SH.timeline(shots) if sh.name.startswith("SX")]
    if sx:
        sh, f0, f1 = sx[0]
        n = 30
        for k in range(n + 1):
            scene.view_settings.exposure = SHOT_EXPOSURE["SX"] - 10.0 * (k / n) ** 1.6
            scene.view_settings.keyframe_insert("exposure", frame=f1 - n + k)
    if scene.animation_data and scene.animation_data.action:
        for fc in _fcurves(scene.animation_data.action):
            if fc.data_path in ("view_settings.exposure", "view_settings.white_balance_temperature"):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"


FOCUS = {"S1": 760.0, "S2": 45.0, "S3": "Car3", "S4": "nose", "S5": 120.0, "S6": 9.5, "S7": 4.2, "S8": "nose", "S9": 60.0, "SX": 80.0}


def make_cameras(scene, shots, res):
    tl = SH.timeline(shots)
    cams = []
    for sh, f0, f1 in tl:
        cd = bpy.data.cameras.new(sh.name)
        cd.lens = sh.lens; cd.sensor_width = 36.0
        cd.clip_start = 0.05; cd.clip_end = 20000
        ob = bpy.data.objects.new("CAM_" + sh.name, cd)
        scene.collection.objects.link(ob)
        rng = np.random.default_rng(abs(hash(sh.name)) % 2**32)
        ob.rotation_mode = "XYZ"
        if sh.attach:
            parent = bpy.data.objects[sh.attach[0]]
            ob.parent = parent
            ob.location = sh.attach[1]
            if sh.name.startswith("S5"):
                ob.rotation_euler = (math.radians(86.5), 0, math.radians(-90))     # look forward (+x), slightly down
            else:
                ob.rotation_euler = (math.radians(79.0), 0, math.radians(97))      # look back (-x) and across at the pantograph
            fr = np.arange(f0, f1 + 2, dtype=np.float32)
            j = rng.normal(0, sh.shake, (len(fr), 3))
            for k in range(3):
                bl.set_keys(ob, "location", k, fr, sh.attach[1][k] + j[:, k] * (0.2 if k < 2 else 1.0))
        else:
            fr, locs, rots = [], [], []
            prev = None
            from mathutils import Vector
            for f in range(f0, f1 + 2):
                for sub in (0.0, 0.5):
                    t = sh.sim((f - f0 + sub) / SH.FPS)
                    pos = sh.cam_fn(t)
                    aim = sh.aim_fn(t) if sh.aim_fn is not None else _train_aim(sh, t)
                    d = Vector(tuple(aim)) - Vector(tuple(pos))
                    q = d.to_track_quat("-Z", "Y")
                    e = q.to_euler("XYZ", prev) if prev is not None else q.to_euler("XYZ")
                    prev = e.copy()
                    ex, ez = e.x, e.z
                    if sh.shake:
                        ex += rng.normal(0, sh.shake) * 0.002; ez += rng.normal(0, sh.shake) * 0.002
                    if sh.jolt:
                        if f == f0 and sub == 0.0:
                            s_cam = float(A.nearest_s(np.array([pos[0]]), np.array([pos[1]]))[0][0])
                        dyaw, dpitch, dlat = SH.pressure_jolt(sh, t, s_cam)
                        ex += dpitch; ez += dyaw
                        th = A.heading(s_cam)
                        pos = np.asarray(pos, float) + dlat * np.array([-math.sin(th), math.cos(th), 0.0])
                    fr.append(f + sub); locs.append(tuple(pos)); rots.append((ex, e.y, ez))
            fr = np.array(fr, np.float32); locs = np.array(locs); rots = np.array(rots)
            for k in range(3):
                bl.set_keys(ob, "location", k, fr, locs[:, k]); bl.set_keys(ob, "rotation_euler", k, fr, rots[:, k])
            ob.location = tuple(locs[0])
        if sh.lens_fn:
            for f in range(f0, f1 + 2): cd.lens = sh.lens_fn(sh.sim((f - f0) / SH.FPS)); cd.keyframe_insert("lens", frame=f)
        if sh.fstop:
            cd.dof.use_dof = True; cd.dof.aperture_fstop = sh.fstop
            foc = FOCUS.get(sh.name[:2], 50.0)
            if foc == "nose":                                     # focus puller on the nose: keyed distance to 3 m behind the tip
                ff = np.arange(f0, f1 + 2, dtype=np.float32); dd = []
                for f in ff:
                    t = sh.sim((f - f0) / SH.FPS); q = A.frame(np.array([sh.s_head(t) - 3.0]), A.track_offset())[0][0] + np.array([0, 0, 1.7]); dd.append(float(np.linalg.norm(np.asarray(sh.cam_fn(t)) - q)))
                for f, d in zip(ff, dd): cd.dof.focus_distance = d; cd.dof.keyframe_insert("focus_distance", frame=float(f))
            elif isinstance(foc, str):
                cd.dof.focus_object = bpy.data.objects[foc]       # focus puller follows the lead car
            else:
                cd.dof.focus_distance = foc
        m = scene.timeline_markers.new(sh.name, frame=f0); m.camera = ob
        cams.append(ob)
    scene.camera = cams[0]
    return cams


def _train_aim(sh, t):
    """Default aim: operator following the train (drone/heli shots)."""
    off = A.track_offset()
    if sh.name.startswith("S3"):
        # drone: looks ahead-left first, then the operator pans to follow the nose as it passes and recedes
        cam = sh.cam_fn(t)
        nose = A.frame(np.array([sh.s_head(t)]), off)[0][0] + np.array([0, 0, 2.0])
        ahead = A.frame(np.array([1650 + 26 * t + 120]), off)[0][0] + np.array([0, 0, 1.0])
        w = np.clip((sh.s_head(t) - (1650 + 26 * t) + 60) / 120, 0, 1)
        return ahead * (1 - w) + nose * w
    if sh.name.startswith("S4"):
        along = 9.0 - 4.5 * float(np.clip(t / 9.0, 0, 1))       # locked on the nose, a little lead room as it fills the frame
        return A.frame(np.array([sh.s_head(t) - along]), off)[0][0] + np.array([0, 0, 1.75])
    return A.frame(np.array([sh.s_head(t)]), off)[0][0]


def build(assets, out, quality="preview", veg=True, texdir=None, only_shots=None, pack=False, parts=("hills", "s2")):
    t0 = time.time()
    q = QUALITY[quality]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    bl.set_cycles(sc, samples=q["samples"])
    sc.render.resolution_x, sc.render.resolution_y = q["res"]
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5           # 180-degree shutter
    sc.render.motion_blur_position = "START"
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"    # v3: filmic contrast, deeper blacks, same highlight roll-off
    except TypeError:
        pass
    texdir = texdir or os.path.join(os.path.dirname(out), "textures")
    os.makedirs(texdir, exist_ok=True)
    tex = tex_paths(assets)

    log("sky + haze")
    # v3: late-afternoon golden light, sun 19 deg high in the WSW (measured from the HDRI: u 0.6004, 19.1 deg),
    # turned so it shines straight down the cutting onto the portal and lights the eastbound views from behind.
    # (v1/v2 used a 4.6 deg sunrise: the cutting, portal and finale sat in deep blue shade.)
    # (v3) cumulus sky (table_mountain_2, sun measured at 8k: u 0.6383, 7.3 deg) instead of the cloudless puresky:
    # the flat blue sky made every wide shot read synthetic. Low golden-hour sun, warmer and weaker (air mass).
    sun, sun_dir = W.build_sky(sc, os.path.join(assets, "hdri", "table_mountain_2_puresky_8k.hdr"),
                               sun_azimuth_deg=260.3, hdri_sun=SKY_SUN, sun_color=(1.0, 0.74, 0.48),
                               sun_energy=13.5)
    cw = bl.collection("World")
    from . import post
    post.setup(sc, haze_on=False)                         # bloom + grade only; atmosphere is analytic fog in the shaders

    log("terrain")
    pimg_path = os.path.join(texdir, "paddies.png")
    if not os.path.exists(pimg_path):
        c2_ = [sh_ for sh_ in SH.build_shots() if sh_.name.startswith("S2")][0].cam_fn(0.0)
        W.paddy_image(pimg_path, force_green=[(float(c2_[0]), float(c2_[1]), 70.0)])
    pimg = bpy.data.images.load(pimg_path)
    PADDY_PATH[0] = pimg_path
    mats = dict(terrain=W.terrain_material(tex, pimg))
    far, strip = W.build_terrain(cw, mats)
    W.build_river(cw)
    from . import valley as VY
    W.build_roads(cw, tex, VY.hamlet_discs())

    log("infrastructure")
    ci = bl.collection("Railway")
    infra.build_viaduct(ci, tex)
    infra.build_piers(ci, tex, lambda x, y: float(W.natural_ground(np.array([x]), np.array([y]))[0]))
    infra.build_track(ci, tex, A.S_MIN + 20, A.TUNNEL_S + 280)
    infra.build_noise_barriers(ci, 3260.0, 3500.0)       # clear of the S4 and S8 nose shots
    ocs = infra.build_ocs(ci, A.S_MIN + 30, A.TUNNEL_S + 270)
    build_tunnel(ci, tex)
    infra.build_furniture(ci, lambda x, y: float(W.natural_ground(np.array([x]), np.array([y]))[0]))
    infra.build_cutting_details(ci, tex)
    infra.build_signs(ci, texdir)
    log("valley")
    land = VY.build(cw, assets, tex, log)
    from . import props as PR
    PR.power_lines(cw)
    if veg:
        if "hills" in parts: VY.build_hills(cw, assets, land["lib"], _sightline_mask, log)
        if "s2" in parts: VY.build_s2(cw, assets, land["lib"], land["plots"], land["plots"].z, log)

    log("train")
    ct = bl.collection("Train")
    res = TR.build_train(texdir, ct)
    for car in res["cars"]:
        if car.name == "Car8":
            car["rev"] = 1
    log("wake effects")
    from . import wake
    wake.build_wake_effects(bl.collection("Wake"), lambda x, y: W.ground(x, y))
    log("cameras + animation")
    shots = SH.build_shots()
    animate(sc, res, ocs, shots)
    key_grass_wake(shots)
    from . import specs as _S
    cl = bpy.data.lights.new("CabFill", "AREA"); cl.shape = "RECTANGLE"; cl.size, cl.size_y = 1.5, .8; cl.energy = 60.0; cl.color = (.86, .93, 1.0)
    co_ = bpy.data.objects.new("CabFill", cl); sc.collection.objects.link(co_); co_.parent = bpy.data.objects["Car1"]; co_.location = (_S.END_FRONT_BOGIE_X + _S.TRUCK_CENTRES / 2 - 6.15, 0, 3.35); co_.visible_camera = co_.visible_glossy = False      # sky light bounced round the cab
    make_cameras(sc, shots, res)
    key_shot_exposure(sc, shots)
    key_shutter(sc, shots)
    for ob in res["wheelsets"]:
        try:
            ob.cycles.motion_steps = 6
        except Exception:
            pass
    from . import fog
    log("atmospheric fog in", fog.apply(sc, sun_dir, s_mist=0.0004, s_haze=0.00006, sun_col=(1.0, 0.82, 0.60)),
        "materials")   # v3: afternoon - thin ground haze, clearer mid-distance
    # (v3) per-shot sun: three-quarter back light (sun 35-55 deg off the lens axis, just outside frame) for the valley
    # shots that had it behind the camera and looked flat; S5-S7, S9, SX keep the real sun down the cutting
    W.key_sun_per_shot(sc, sun, SKY_SUN, [(f0, SUN_AZ.get(sh.name[:2]), SUN_LIFT.get(sh.name[:2], 0.)) for sh, f0, f1 in SH.timeline(shots)], 260.3)
    sc.render.film_transparent = False
    bpy.ops.file.make_paths_relative() if False else None
    log("8-bit textures:", eight_bit_textures(texdir))
    if pack:
        log("packing all images into the .blend")
        bpy.ops.file.pack_all()
    log("saving", out)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
    log(f"done in {time.time() - t0:.0f} s")
    return sc


def build_tunnel(coll, tex):
    """Double-track HSR tunnel (horseshoe, ~100 m2) with an oblique 'hat-brim' portal."""
    con = infra.concrete("PortalConcrete", tex.get("concrete"), (0.88, 0.87, 0.84), 0.22)
    R = 6.8
    prof_out, prof_in = [], []
    for k in range(25):
        a = math.radians(-10 + 200 * k / 24)
        prof_out.append(((R + 0.7) * math.cos(a), 1.2 + (R + 0.7) * math.sin(a)))
        prof_in.append((R * math.cos(a), 1.2 + R * math.sin(a)))
    prof = prof_out + prof_in[::-1]
    o = infra.sweep("TunnelLining", [(y, z - 0.9) for y, z in prof], A.TUNNEL_S - 10, A.TUNNEL_S + 290, 2.0, coll=coll, mat=con, closed=True)
    # oblique cut: push the lower front vertices back into the hill (hat-brim portal ~ 1:1.5 slope)
    me = o.data
    s0 = A.TUNNEL_S - 10
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    s_v, lat_v = A.nearest_s(co[:, 0], co[:, 1])
    front = s_v < s0 + 1.0
    h = co[:, 2] - (A.RAIL_Z - 0.9)
    shift = np.clip(10.0 - h * 0.75, 0, 10.0)
    th = A.heading(s_v)
    co[front, 0] += np.cos(th[front]) * shift[front]; co[front, 1] += np.sin(th[front]) * shift[front]
    me.vertices.foreach_set("co", co.ravel()); me.update()
    wing_walls(coll, con, R + .7)
    # (v3) portal dressing for the finale: granite name plaque on the hood crown (gold characters), a concrete
    # collar band along the oblique edge, and the row of wall lamps every 25 m fading into the dark
    from .trainparts import box, setmat
    import os as _os
    font = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    plq = infra._sign_material("TunnelName", "桂 岭 隧 道" if _os.path.exists(font) else "GUILING TUNNEL", (1024, 256),
                               bg=(22, 22, 24), fg=(214, 176, 92), font=font if _os.path.exists(font) else None, border=True,
                               texdir=_os.path.join(_os.path.dirname(tex["concrete"]["diff"]), "..", "..", "signs"))
    O, T, N, U = infra._frames_flat(np.array([A.TUNNEL_S - 5.2]))
    O, T, N = O[0], T[0], N[0]
    top = (A.RAIL_Z - 0.9) + 1.2 + R + 0.7
    pl = infra._plate("TunnelPlaque", 4.6, 1.15, plq, coll)
    pl.location = tuple(O + np.array([0, 0, top - O[2] + 0.35]))
    pl.rotation_euler = (0, 0, math.atan2(T[1], T[0]) - math.pi / 2)        # faces the approaching train (-T)
    base_m = infra.concrete("PlaqueBase", tex.get("concrete"), (0.7, 0.69, 0.66), 0.3)
    back_m = infra.concrete("PlaqueBack", tex.get("concrete"), (0.58, 0.57, 0.54), 0.32)
    # Solid stone/concrete backing slab behind the thin plaque (+T = tunnel side): hides rear from S9 above portal
    # with 1 cm clearance behind the front face (zero Z-fighting) while leaving front text untouched for SX.
    bk = setmat(box("TunnelPlaqueBack", (0.24, 4.72, 1.20), (0, 0, 0), coll), back_m)
    bk.location = tuple(O + T * 0.13 + np.array([0, 0, top - O[2] + 0.35 + 0.60]))
    bk.rotation_euler = (0, 0, math.atan2(T[1], T[0]))
    b = setmat(box("TunnelPlaqueBase", (0.5, 5.0, 0.4), (0, 0, 0), coll), base_m)
    b.location = tuple(O + np.array([0, 0, top - O[2] + 0.15])); b.rotation_euler = (0, 0, math.atan2(T[1], T[0]))
    lamp = M.principled("TunnelLamp", (1.0, 0.85, 0.6), 0.0, 0.3, emission=(1.0, 0.82, 0.55), estrength=40.0)
    for s_l in np.arange(A.TUNNEL_S + 12, A.TUNNEL_S + 290, 25):
        Ol, Tl, Nl, Ul = infra._frames_flat(np.array([s_l]))
        for side in (-1, 1):
            p_ = Ol[0] + Nl[0] * side * (R - 0.25) + np.array([0, 0, 4.2])
            lb = setmat(box(f"TunLamp{int(s_l)}_{side}", (0.6, 0.12, 0.12), tuple(p_), coll), lamp)
            lb.rotation_euler = (0, 0, math.atan2(Tl[0][1], Tl[0][0]))
    # interior lights every 50 m (dim)
    for s in np.arange(A.TUNNEL_S + 40, A.TUNNEL_S + 290, 50):
        ld = bpy.data.lights.new(f"TunLight{s:.0f}", "POINT"); ld.energy = 60; ld.color = (1.0, 0.85, 0.6); ld.shadow_soft_size = 0.2
        lo = bpy.data.objects.new(f"TunLight{s:.0f}", ld); coll.objects.link(lo)
        p = infra._frames_flat(np.array([s]))[0][0]
        lo.location = (p[0], p[1], p[2] + 5.5)
    return o


def wing_walls(coll, con, Ro):
    """Retaining walls either side of the oblique hood (top follows the 1:1 hillside), and earth filled in behind the hood."""
    S = A.TUNNEL_S; ss = np.arange(S - 19.0, S + 1.5, .5); O, T, N, U = infra._frames_flat(ss); z0 = A.RAIL_Z - .9 + 1.2; bot = A.RAIL_Z - 1.6
    fill = []
    for sd in (-1, 1):
        zt = np.array([W.ground(np.array([o[0] + n[0] * sd * 8.3]), np.array([o[1] + n[1] * sd * 8.3]))[0] for o, n in zip(O, N)]); top = np.maximum(zt + .28, A.RAIL_Z - .3); V, F = [], []
        for i in range(len(ss)):
            for lat, z in ((7.05, bot), (7.05, top[i]), (7.0, top[i]), (7.0, top[i] + .16), (8.05, top[i] + .16), (8.05, top[i] - .7)): q = O[i] + N[i] * sd * lat; V.append((q[0], q[1], z))
        for i in range(len(ss) - 1):
            for k in range(5): a = i * 6 + k; f = (a, a + 1, a + 7, a + 6); F.append(f if sd < 0 else f[::-1])
        for i in (0, len(ss) - 1): F.append(tuple(range(i * 6, i * 6 + 6)))
        ob = W.new_mesh_object(f"WingWall{sd:+d}", np.array(V), F, coll, smooth=False); ob.data.materials.append(con); ob.data.uv_layers.new(name="UVMap"); uv = [(ss[v // 6], V[v][2]) for f in F for v in f]; ob.data.uv_layers[0].data.foreach_set("uv", np.array(uv, np.float32).ravel())
        if sd > 0:                                                  # invert: the floor under the track from the cutting into the bore
            sf = np.arange(S - 18.0, S + 292.0, 4.0); Of, Tf, Nf, Uf = infra._frames_flat(sf); V = [tuple(np.array([*(o[:2] + n[:2] * q), A.RAIL_Z - .87])) for o, n in zip(Of, Nf) for q in (-7.3, 7.3)]; F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(sf) - 1)]
            ob = W.new_mesh_object("TunnelInvert", np.array(V), F, coll, smooth=False); ob.data.materials.append(con); ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array([(sf[v // 2], (v % 2) * 14.6) for f in F for v in f], np.float32).ravel())
        V, F = [], []                                              # backfill between the hillside and the round shoulder of the hood
        for i in range(len(ss)):
            z = zt[i]; h = z - (A.RAIL_Z - .9); s_front = S - 10 + float(np.clip(10 - h * .75, 0, 10)); li = math.sqrt(max(Ro ** 2 - (z - z0) ** 2, 0.)) if z > z0 else Ro
            if ss[i] < s_front + .2: li = 7.6
            for lat, dz in ((8.6, .05), (8.0, .02), ((8 + li) / 2, -.05), (li - .25, -.12)): q = O[i] + N[i] * sd * lat; V.append((q[0], q[1], z + dz))
        for i in range(len(ss) - 1):
            for k in range(3): a = i * 4 + k; f = (a, a + 1, a + 5, a + 4); F.append(f if sd > 0 else f[::-1])
        ob = W.new_mesh_object(f"PortalFill{sd:+d}", np.array(V), F, coll, smooth=True); fill.append(ob)
    return fill


def _sightline_mask(p, clear=9.0):
    """False for points close to any static camera's line of sight (and around the camera)."""
    keep = np.ones(len(p), bool)
    for sh in SH.build_shots():
        if sh.attach or sh.cam_fn is None or sh.aim_fn is None:
            continue
        # (v3) the whole shot, not just its first frame: the S8 600 mm lens follows the train for 9 s and a single
        # fir on the rim in front of it blacked out the frame; long lenses keep their full line of sight clear
        for t in np.linspace(0.0, sh.sim_dur, 13 if sh.lens >= 100 else 5):     # long lenses pan: sample densely
            c = np.asarray(sh.cam_fn(t)); a = np.asarray(sh.aim_fn(t))
            d = a - c; L = np.linalg.norm(d); d = d / L
            long = sh.lens >= 100
            # the points are tree BASES: test the whole trunk-to-crown height (0-18 m), a fir standing below the
            # line of sight reaches up into it (that is what kept blocking the 600 mm frame)
            beyond = ((p - c) @ d) > L + 3.0                     # behind the target: cannot block the view of it
            for hz in (0.0, 6.0, 12.0, 18.0):
                v = p + np.array([0.0, 0.0, hz]) - c
                tt = np.clip(v @ d, 0, L if long else min(L, 400))
                dist = np.linalg.norm(v - tt[:, None] * d[None, :], axis=1)
                keep &= beyond | (dist > np.maximum(14.0 if long else clear, 0.04 * tt))
            keep &= np.linalg.norm(p - c, axis=1) > (45.0 if long else 20.0)   # nothing growing right at the camera
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--quality", default="preview"); ap.add_argument("--no-veg", action="store_true")
    ap.add_argument("--texdir", default=None); ap.add_argument("--pack", action="store_true")
    ap.add_argument("--samples", type=int, default=None); ap.add_argument("--parts", default="hills,s2")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    if a.samples:
        QUALITY[a.quality]["samples"] = a.samples
    build(a.assets, a.out, a.quality, not a.no_veg, a.texdir, pack=a.pack, parts=tuple(a.parts.split(",")))


if __name__ == "__main__":
    main()
