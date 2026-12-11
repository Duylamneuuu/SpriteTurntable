#!/usr/bin/env python3
"""Headless Blender baker for directional character sprites."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
# The private game-specific effect generator is not part of this release.


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="SpriteTurntable: Blender baker")
    parser.add_argument("--job", required=True, help="Path to job config JSON")
    parser.add_argument("--grip-check", action="store_true", help="Render weapon grip check grid only")
    return parser.parse_args(argv)


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def hex_to_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return (pow(r, 2.2), pow(g, 2.2), pow(b, 2.2), alpha)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def ensure_collection(name: str, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def move_to_collection(obj, target_col) -> None:
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    target_col.objects.link(obj)


def import_model(filepath: Path, target_col) -> list:
    before = set(bpy.data.objects)
    ext = filepath.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported model extension: {filepath}")
    imported = []
    for obj in bpy.data.objects:
        if obj in before:
            continue
        col_names = [c.name for c in obj.users_collection]
        if col_names and all(cn == "glTF_not_exported" for cn in col_names):
            obj.hide_render = True
            obj.hide_viewport = True
            continue
        move_to_collection(obj, target_col)
        imported.append(obj)
    return imported


def pick_eevee_engine() -> str:
    items = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
    if "BLENDER_EEVEE" in items:
        return "BLENDER_EEVEE"
    if "BLENDER_EEVEE_NEXT" in items:
        return "BLENDER_EEVEE_NEXT"
    return "CYCLES"


def assign_action(arm_obj, action) -> None:
    if arm_obj is None:
        return
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()
    arm_obj.animation_data.action = action
    if action is not None and hasattr(action, "slots") and len(action.slots) > 0:
        chosen = None
        for slot in action.slots:
            if getattr(slot, "target_id_type", "OBJECT") == "OBJECT":
                chosen = slot
                break
        arm_obj.animation_data.action_slot = chosen if chosen is not None else action.slots[0]


def set_frame(scene, frame_val: float) -> None:
    f_int = int(math.floor(frame_val))
    sub = float(frame_val - f_int)
    scene.frame_set(f_int, subframe=sub)
    bpy.context.view_layer.update()


def find_bone_name(arm_obj, candidates: list[str]) -> str | None:
    bones = arm_obj.data.bones
    for cand in candidates:
        if cand in bones:
            return cand
    lower_map = {b.name.lower(): b.name for b in bones}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        suffix = cand.split(":")[-1].lower()
        for b in bones:
            if b.name.lower().endswith(suffix):
                return b.name
    return None


def eval_meshes_bbox(mesh_objs: list) -> tuple[Vector, Vector]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    xs, ys, zs = [], [], []
    for obj in mesh_objs:
        if obj.type != "MESH" or obj.hide_render:
            continue
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        try:
            mw = ev.matrix_world
            for v in me.vertices:
                w = mw @ v.co
                xs.append(w.x)
                ys.append(w.y)
                zs.append(w.z)
        finally:
            ev.to_mesh_clear()
    if not xs:
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.75))
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def match_action(clip_cfg: dict):
    actions = list(bpy.data.actions)
    pattern = clip_cfg.get("action_match", clip_cfg["name"]).lower()
    exact = [a for a in actions if a.name.lower() == pattern]
    if exact:
        return exact[0]
    contains = [a for a in actions if pattern in a.name.lower()]
    if contains:
        return contains[0]
    # Also match preset style like "tripo_retarget_idle" or NLA/suffix
    tokens = [t for t in pattern.replace("-", "_").split("_") if t]
    for a in actions:
        an = a.name.lower()
        if all(t in an for t in tokens):
            return a
    raise RuntimeError(
        f"No matching action for clip '{clip_cfg['name']}' (match='{pattern}'). Available actions: {[a.name for a in actions]}"
    )


def build_directions(preset_cfg: dict, num_dirs: int) -> list[dict]:
    mode = preset_cfg.get("direction_mode", "clockwise_from_south")
    if mode == "side_lr" or (num_dirs == 2 and preset_cfg.get("pitch_deg", 20.0) == 0.0):
        # Side-view: E (facing +X screen right) = +90 deg Z yaw from -Y front, W (facing -X screen left) = -90 deg
        return [
            {"index": 0, "name": "E", "yaw_deg": 90.0},
            {"index": 1, "name": "W", "yaw_deg": -90.0},
        ]
    names_8 = ["S", "SW", "W", "NW", "N", "NE", "E", "SE"]
    names_4 = ["S", "W", "N", "E"]
    dirs = []
    # Camera sits on -Y looking toward +Y. Rotating object by +yaw around Z turns front (-Y) clockwise:
    # +45 deg around Z moves vector (0,-1,0) -> (0.707,-0.707,0) showing character's left/SW side? Wait:
    # Let's check right-hand rule around +Z: Rz(+a)*(0,-1,0) = (sin(a), -cos(a), 0).
    # For a=+90 deg: front (-Y) points +X (screen right!). Wait: if character walks West (screen left, -X), front should point -X!
    # So for S -> SW -> W -> NW -> N -> NE -> E -> SE (clockwise looking top-down: S is down/-Y, W is left/-X, N is up/+Y, E is right/+X):
    # To make character face W (-X), we rotate front (0,-1,0) by -90 deg around Z -> (-1, 0, 0).
    # Thus yaw_deg = -i * (360.0 / num_dirs)! Let's verify:
    # i=0 (S): 0 deg -> faces -Y (directly at camera)
    # i=1 (SW): -45 deg -> faces (-0.707, -0.707, 0) (down-left)
    # i=2 (W): -90 deg -> faces (-1, 0, 0) (screen left)
    # i=4 (N): -180 deg -> faces (0, +1, 0) (away from camera)
    # i=6 (E): -270 deg (+90 deg) -> faces (+1, 0, 0) (screen right)
    for i in range(num_dirs):
        yaw = -i * (360.0 / num_dirs)
        if num_dirs == 1:
            name = "S"
        elif num_dirs == 4:
            name = names_4[i]
        elif num_dirs == 8:
            name = names_8[i]
        else:
            name = f"D{i:02d}"
        dirs.append({"index": i, "name": name, "yaw_deg": yaw})
    return dirs


def prepare_weapon(weapon_path: Path, weapon_col, cfg_weapon: dict) -> tuple[object, Vector, Vector]:
    objs = import_model(weapon_path, weapon_col)
    bpy.context.view_layer.update()
    mesh_objs = [o for o in objs if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh found in weapon file {weapon_path}")

    # Merge into a single mesh cleanly using raw mesh data in world space
    bm = bmesh.new()
    materials = []
    mat_index_map = {}

    for obj in mesh_objs:
        me = obj.data
        local_mats = []
        for m in me.materials:
            if m not in mat_index_map:
                mat_index_map[m] = len(materials)
                materials.append(m)
            local_mats.append(mat_index_map[m])
        temp_bm = bmesh.new()
        temp_bm.from_mesh(me)
        temp_bm.transform(obj.matrix_world)
        for face in temp_bm.faces:
            if local_mats and face.material_index < len(local_mats):
                face.material_index = local_mats[face.material_index]
        merged_me = bpy.data.meshes.new("_tmp_w")
        temp_bm.to_mesh(merged_me)
        temp_bm.free()
        bm.from_mesh(merged_me)
        bpy.data.meshes.remove(merged_me)

    # Unlink & remove original imported weapon objects
    for obj in objs:
        obj.parent = None
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()

    # Auto-orient longest axis along +Y, crossguard along X, grip at (0,0,0), tip at +Y
    verts = bm.verts
    if cfg_weapon.get("auto_orient", True):
        xs = [v.co.x for v in verts]
        ys = [v.co.y for v in verts]
        zs = [v.co.z for v in verts]
        spans = [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)]
        longest = spans.index(max(spans))
        if longest == 0:
            rot = Matrix.Rotation(math.pi / 2.0, 4, "Z")
            for v in verts:
                v.co = rot @ v.co
        elif longest == 2:
            rot = Matrix.Rotation(-math.pi / 2.0, 4, "X")
            for v in verts:
                v.co = rot @ v.co

        # Decide which Y end has the crossguard (widest cross-section in lower 45% vs upper 55%)
        ys = [v.co.y for v in verts]
        y_min, y_max = min(ys), max(ys)
        y_len = max(1e-5, y_max - y_min)
        n_bins = 12
        bin_spans = []
        for bi in range(n_bins):
            lo = y_min + (bi / n_bins) * y_len
            hi = y_min + ((bi + 1) / n_bins) * y_len
            pts = [v.co for v in verts if lo <= v.co.y <= hi]
            if len(pts) < 3:
                bin_spans.append((0.0, 0.0, 0.0))
            else:
                sx = max(p.x for p in pts) - min(p.x for p in pts)
                sz = max(p.z for p in pts) - min(p.z for p in pts)
                bin_spans.append((max(sx, sz), sx, sz))
        widest_idx = max(range(n_bins), key=lambda i: bin_spans[i][0])
        if widest_idx >= n_bins // 2:
            flip = Matrix.Rotation(math.pi, 4, "Z")
            for v in verts:
                v.co = flip @ v.co
            widest_idx = (n_bins - 1) - widest_idx

        # Align crossguard widest span with X (if Z span at widest slice > X span, rotate 90 around Y)
        ys = [v.co.y for v in verts]
        y_min, y_max = min(ys), max(ys)
        y_len = max(1e-5, y_max - y_min)
        lo = y_min + (widest_idx / n_bins) * y_len
        hi = y_min + ((widest_idx + 1) / n_bins) * y_len
        guard_pts = [v.co for v in verts if lo <= v.co.y <= hi]
        if guard_pts:
            gsx = max(p.x for p in guard_pts) - min(p.x for p in guard_pts)
            gsz = max(p.z for p in guard_pts) - min(p.z for p in guard_pts)
            if gsz > gsx:
                rot_y = Matrix.Rotation(math.pi / 2.0, 4, "Y")
                for v in verts:
                    v.co = rot_y @ v.co

        # Center X/Z at grip and place grip center (~60% from pommel to crossguard) at Y=0
        ys = [v.co.y for v in verts]
        y_min, y_max = min(ys), max(ys)
        y_len = max(1e-5, y_max - y_min)
        y_guard = y_min + ((widest_idx + 0.5) / n_bins) * y_len
        y_grip = y_min + 0.55 * (y_guard - y_min)
        hilt_pts = [v.co for v in verts if v.co.y <= y_guard]
        cx = sum(p.x for p in hilt_pts) / len(hilt_pts) if hilt_pts else 0.0
        cz = sum(p.z for p in hilt_pts) / len(hilt_pts) if hilt_pts else 0.0

        target_len = float(cfg_weapon.get("target_length_m", 1.10))
        cs = float(cfg_weapon.get("cross_section_scale", 1.0))
        scale = target_len / y_len
        for v in verts:
            v.co = Vector(((v.co.x - cx) * scale * cs, (v.co.y - y_grip) * scale, (v.co.z - cz) * scale * cs))

        y_guard_scaled = (y_guard - y_grip) * scale
        y_tip_scaled = (y_max - y_grip) * scale
    else:
        sf = float(cfg_weapon.get("scale_factor", 1.0))
        if abs(sf - 1.0) > 1e-4:
            for v in verts:
                v.co = v.co * sf
        ys = [v.co.y for v in verts]
        y_guard_scaled = float(cfg_weapon.get("trail_base_y", 0.15))
        y_tip_scaled = float(cfg_weapon.get("trail_tip_y", max(ys) if ys else 0.5))

    bm.normal_update()
    w_mesh = bpy.data.meshes.new("SPRITE_TURNTABLE_WEAPON_MESH")
    bm.to_mesh(w_mesh)
    bm.free()
    for m in materials:
        w_mesh.materials.append(m)

    w_obj = bpy.data.objects.new("SPRITE_TURNTABLE_WEAPON", w_mesh)
    weapon_col.objects.link(w_obj)
    if not cfg_weapon.get("auto_orient", True) and "trail_base_local" in cfg_weapon and "trail_tip_local" in cfg_weapon:
        return w_obj, Vector(cfg_weapon["trail_base_local"]), Vector(cfg_weapon["trail_tip_local"])
    return w_obj, Vector((0.0, y_guard_scaled, 0.0)), Vector((0.0, y_tip_scaled, 0.0))


def attach_weapon_to_bone(w_obj, arm_obj, bone_name: str, cfg_weapon: dict) -> None:
    w_obj.parent = arm_obj
    w_obj.parent_type = "BONE"
    w_obj.parent_bone = bone_name
    w_obj.matrix_parent_inverse = Matrix.Identity(4)

    # Note: In Blender Bone-parenting, origin sits at the bone TAIL!
    # Shift along bone -Y by bone length * palm_shift_factor so origin sits inside the palm (mid-bone/head).
    bone_len = arm_obj.data.bones[bone_name].length
    loc = Vector(cfg_weapon.get("offset_loc", [0.0, 0.0, 0.0]))
    loc.y -= bone_len * float(cfg_weapon.get("palm_shift_factor", 0.55))
    rot_deg = cfg_weapon.get("offset_rot_deg", [0.0, 0.0, 0.0])
    w_obj.location = loc
    w_obj.rotation_mode = "XYZ"
    w_obj.rotation_euler = Euler(
        (math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])),
        "XYZ",
    )


def find_base_color_link(orig_mat):
    """Extract Base Color socket link or RGBA default from an imported material."""
    if not orig_mat or not orig_mat.use_nodes or not orig_mat.node_tree:
        return None, (0.55, 0.52, 0.5, 1.0)
    nt = orig_mat.node_tree
    principled = None
    out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].is_linked), None)
    if out_node:
        src_n = out_node.inputs["Surface"].links[0].from_node
        if src_n.type == "BSDF_PRINCIPLED":
            principled = src_n
    if principled is None:
        for n in nt.nodes:
            if n.type == "BSDF_PRINCIPLED":
                principled = n
                break
    if principled is None:
        return None, (0.55, 0.52, 0.5, 1.0)
    bc = principled.inputs.get("Base Color")
    if bc is None:
        return None, (0.55, 0.52, 0.5, 1.0)
    if bc.is_linked:
        return bc.links[0].from_socket, tuple(bc.default_value)
    return None, tuple(bc.default_value)


def clone_upstream_nodes(src_mat, dst_nt, src_socket):
    """Copy texture/UV nodes feeding Principled Base Color into dst_nt."""
    if not src_mat or not src_socket:
        return None
    visited = {}

    def copy_node(src_node):
        if src_node in visited:
            return visited[src_node]
        new_node = dst_nt.nodes.new(src_node.bl_idname)
        new_node.location = (src_node.location.x - 400, src_node.location.y)
        if hasattr(src_node, "node_tree") and hasattr(new_node, "node_tree") and src_node.node_tree is not None:
            new_node.node_tree = src_node.node_tree
        # Copy relevant properties (set mode/data_type BEFORE copying inputs!)
        for prop in ("data_type", "blend_type", "operation", "clamp_result", "clamp_factor", "interpolation", "extension", "uv_map", "layer_name", "attribute_name"):
            if hasattr(src_node, prop) and hasattr(new_node, prop):
                try:
                    setattr(new_node, prop, getattr(src_node, prop))
                except Exception:
                    pass
        if hasattr(src_node, "image") and hasattr(new_node, "image"):
            new_node.image = src_node.image
        for i, inp in enumerate(src_node.inputs):
            if i < len(new_node.inputs) and not inp.is_linked and hasattr(inp, "default_value"):
                try:
                    new_node.inputs[i].default_value = inp.default_value
                except Exception:
                    pass
        visited[src_node] = new_node
        for i, inp in enumerate(src_node.inputs):
            if inp.is_linked:
                lk = inp.links[0]
                up_node = copy_node(lk.from_node)
                out_idx = list(lk.from_node.outputs).index(lk.from_socket)
                dst_nt.links.new(up_node.outputs[out_idx], new_node.inputs[i])
        return new_node

    copied = copy_node(src_socket.node)
    out_idx = list(src_socket.node.outputs).index(src_socket)
    return copied.outputs[out_idx]


def make_normal_material():
    mat = bpy.data.materials.get("SPRITE_TURNTABLE_NORMAL_MAT")
    if mat:
        return mat
    mat = bpy.data.materials.new("SPRITE_TURNTABLE_NORMAL_MAT")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MULTIPLY_ADD"
    mx.inputs[1].default_value = 0.5
    mx.inputs[2].default_value = 0.5

    mz = nt.nodes.new("ShaderNodeMath")
    mz.operation = "MULTIPLY_ADD"
    mz.inputs[1].default_value = 0.5
    mz.inputs[2].default_value = 0.5

    # Camera sits at -Y looking +Y: surface facing camera has world normal Y = -1 -> blue B = +1
    my = nt.nodes.new("ShaderNodeMath")
    my.operation = "MULTIPLY_ADD"
    my.inputs[1].default_value = -0.5
    my.inputs[2].default_value = 0.5

    comb = nt.nodes.new("ShaderNodeCombineColor")
    comb.mode = "RGB"
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], mx.inputs[0])
    nt.links.new(sep.outputs["Z"], mz.inputs[0])
    nt.links.new(sep.outputs["Y"], my.inputs[0])
    nt.links.new(mx.outputs["Value"], comb.inputs["Red"])
    nt.links.new(mz.outputs["Value"], comb.inputs["Green"])
    nt.links.new(my.outputs["Value"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], emis.inputs["Color"])
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_variant_material(orig_mat, mode: str, lighting_cfg: dict):
    if mode == "eevee" or (mode == "mix" and lighting_cfg.get("lighting_mix", 0.35) >= 0.999):
        return orig_mat

    mat_name = f"{orig_mat.name if orig_mat else 'Default'}_SPRITE_TURNTABLE_{mode}"
    existing = bpy.data.materials.get(mat_name)
    if existing:
        return existing

    src_socket, rgba = find_base_color_link(orig_mat)
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bc_socket = clone_upstream_nodes(orig_mat, nt, src_socket)
    if bc_socket is None:
        rgb_node = nt.nodes.new("ShaderNodeRGB")
        rgb_node.outputs["Color"].default_value = rgba
        bc_socket = rgb_node.outputs["Color"]

    if mode == "flat":
        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Strength"].default_value = 1.0
        nt.links.new(bc_socket, emis.inputs["Color"])
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        return mat

    if mode == "toon3":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        ldir = Vector(lighting_cfg.get("toon3_light_dir", [-0.42, -0.62, 0.66])).normalized()
        dot.inputs[1].default_value = (ldir.x, ldir.y, ldir.z)

        mrange = nt.nodes.new("ShaderNodeMapRange")
        mrange.inputs["From Min"].default_value = -1.0
        mrange.inputs["From Max"].default_value = 1.0
        mrange.inputs["To Min"].default_value = 0.0
        mrange.inputs["To Max"].default_value = 1.0

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "CONSTANT"
        bands = lighting_cfg.get("toon3_bands", [[0.0, 0.52], [0.46, 0.78], [0.68, 1.0]])
        elems = ramp.color_ramp.elements
        while len(elems) > 1:
            elems.remove(elems[-1])
        elems[0].position = bands[0][0]
        elems[0].color = (bands[0][1], bands[0][1], bands[0][1], 1.0)
        for pos, val in bands[1:]:
            el = elems.new(pos)
            el.color = (val, val, val, 1.0)

        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0

        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Strength"].default_value = 1.0

        nt.links.new(geom.outputs["Normal"], dot.inputs[0])
        nt.links.new(dot.outputs["Value"], mrange.inputs["Value"])
        nt.links.new(mrange.outputs["Result"], ramp.inputs["Fac"])
        nt.links.new(bc_socket, mul.inputs["A"])
        nt.links.new(ramp.outputs["Color"], mul.inputs["B"])
        nt.links.new(mul.outputs["Result"], emis.inputs["Color"])
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        return mat

    # "mix" mode: blend Emission(BaseColor) and Principled BSDF by lighting_mix
    mix_fac = float(lighting_cfg.get("lighting_mix", 0.35))
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    nt.links.new(bc_socket, emis.inputs["Color"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bc_socket, bsdf.inputs["Base Color"])
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.65

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = max(0.0, min(1.0, mix_fac))
    nt.links.new(emis.outputs["Emission"], mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_trail_material(trail_cfg: dict):
    mat = bpy.data.materials.new("SPRITE_TURNTABLE_SLASH_TRAIL_MAT")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")

    # u = UV.x (0 at blade -> 1 at tail), v = UV.y (0 at base -> 1 at tip)
    inv_u = nt.nodes.new("ShaderNodeMath")
    inv_u.operation = "SUBTRACT"
    inv_u.inputs[0].default_value = 1.0

    # Color mix from outer_hex (tail) to inner_hex (blade edge)
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = hex_to_rgba(trail_cfg.get("outer_hex", "#C82626"))
    mix_col.inputs["B"].default_value = hex_to_rgba(trail_cfg.get("inner_hex", "#FFE6C2"))

    # Alpha mask: (1 - u) * v > 0.22 for crisp un-antialiased pixel band
    alpha_mul = nt.nodes.new("ShaderNodeMath")
    alpha_mul.operation = "MULTIPLY"

    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.16

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], inv_u.inputs[1])
    nt.links.new(inv_u.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(inv_u.outputs["Value"], alpha_mul.inputs[0])
    nt.links.new(sep.outputs["Y"], alpha_mul.inputs[1])
    nt.links.new(alpha_mul.outputs["Value"], gt.inputs[0])

    nt.links.new(mix_col.outputs["Result"], emis.inputs["Color"])
    nt.links.new(gt.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def sample_clip_frames(action, scene, target_fps: float, clip_cfg: dict) -> list[float]:
    r_start, r_end = action.frame_range
    used = clip_cfg.get("used_range", "auto")
    if isinstance(used, list) and len(used) == 2:
        r_start, r_end = float(used[0]), float(used[1])

    src_fps = float(scene.render.fps) / float(scene.render.fps_base or 1.0)
    duration = max(0.25, (r_end - r_start) / max(1.0, src_fps))
    n_frames = max(2, int(round(duration * target_fps)))
    max_f = clip_cfg.get("max_frames")
    if max_f is not None:
        n_frames = min(n_frames, int(max_f))

    loop = bool(clip_cfg.get("loop", True))
    frames = []
    for k in range(n_frames):
        if loop:
            t = r_start + (k / float(n_frames)) * (r_end - r_start)
        else:
            t = r_start + (k / float(max(1, n_frames - 1))) * (r_end - r_start)
        frames.append(t)
    return frames


def precompute_slash_trails(
    clip_name: str,
    frames: list[float],
    scene,
    arm_obj,
    hips_name: str | None,
    inplace_root,
    rot_root,
    w_obj,
    blade_base_local: Vector,
    blade_tip_local: Vector,
    trail_cfg: dict,
    trail_col,
    trail_mat,
) -> dict[int, object]:
    """Build per-frame baked Slash Trail ribbon meshes in SPRITE_TURNTABLE_ROT_ROOT space."""
    if not trail_cfg.get("enabled", False) or w_obj is None:
        return {}
    if clip_name not in trail_cfg.get("clips", ["slash"]):
        return {}

    substeps = int(trail_cfg.get("substeps", 4))
    trail_frames = int(trail_cfg.get("trail_frames", 3))
    min_speed = float(trail_cfg.get("min_tip_speed_mps", 2.5))
    target_fps = float(trail_cfg.get("fps", 12.0))

    rot_root.rotation_euler = (0.0, 0.0, 0.0)
    # Build dense timeline across frame intervals
    dense_samples = []
    # Find reference frame 0 hips XY
    hips_xy0 = Vector((0.0, 0.0))
    if hips_name:
        set_frame(scene, frames[0])
        inplace_root.location = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        hw = arm_obj.matrix_world @ arm_obj.pose.bones[hips_name].matrix.translation
        hips_xy0 = Vector((hw.x, hw.y))

    for fi in range(len(frames)):
        f_cur = frames[fi]
        if fi == 0:
            set_frame(scene, f_cur)
            if hips_name:
                inplace_root.location = (0.0, 0.0, 0.0)
                bpy.context.view_layer.update()
                hw = arm_obj.matrix_world @ arm_obj.pose.bones[hips_name].matrix.translation
                inplace_root.location = (hips_xy0.x - hw.x, hips_xy0.y - hw.y, 0.0)
                bpy.context.view_layer.update()
            base_w = w_obj.matrix_world @ blade_base_local
            tip_w = w_obj.matrix_world @ blade_tip_local
            dense_samples.append((fi, True, base_w.copy(), tip_w.copy()))
            continue

        f_prev = frames[fi - 1]
        for s in range(1, substeps + 1):
            frac = s / float(substeps)
            f_val = f_prev + frac * (f_cur - f_prev)
            set_frame(scene, f_val)
            if hips_name:
                inplace_root.location = (0.0, 0.0, 0.0)
                bpy.context.view_layer.update()
                hw = arm_obj.matrix_world @ arm_obj.pose.bones[hips_name].matrix.translation
                inplace_root.location = (hips_xy0.x - hw.x, hips_xy0.y - hw.y, 0.0)
                bpy.context.view_layer.update()
            base_w = w_obj.matrix_world @ blade_base_local
            tip_w = w_obj.matrix_world @ blade_tip_local
            dense_samples.append((fi, s == substeps, base_w.copy(), tip_w.copy()))

    # Compute tip speed at each dense sample
    dt = 1.0 / (target_fps * max(1, substeps))
    speeds = [0.0]
    for i in range(1, len(dense_samples)):
        dist = (dense_samples[i][3] - dense_samples[i - 1][3]).length
        speeds.append(dist / dt)

    frame_to_dense_idx = {}
    for idx, (fi, is_key, _, _) in enumerate(dense_samples):
        if is_key:
            frame_to_dense_idx[fi] = idx

    trail_objs = {}
    window = trail_frames * substeps
    min_frame_idx = int(trail_cfg.get("min_frame_idx", 1))
    max_frame_idx = int(trail_cfg.get("max_frame_idx", len(frames) - 1))
    for fi, end_idx in frame_to_dense_idx.items():
        if fi < min_frame_idx or fi > max_frame_idx:
            continue
        start_idx = max(0, end_idx - window)
        seg = dense_samples[start_idx : end_idx + 1]
        seg_speeds = speeds[start_idx : end_idx + 1]
        if len(seg) < 3 or max(seg_speeds) < min_speed:
            continue

        # Trim trailing quiet samples at start
        active_indices = [i for i, sp in enumerate(seg_speeds) if sp >= min_speed * 0.65]
        if not active_indices:
            continue
        first_active = max(0, active_indices[0] - 1)
        seg = seg[first_active:]
        if len(seg) < 3:
            continue

        # Smooth the arc points with 2 passes of Chaikin corner-cutting for zero polygonal kinking
        raw_pts = [(pb.copy(), pt.copy()) for (_, _, pb, pt) in seg]
        for _ in range(2):
            if len(raw_pts) < 2:
                break
            sm = [raw_pts[0]]
            for pi in range(len(raw_pts) - 1):
                b0, t0 = raw_pts[pi]
                b1, t1 = raw_pts[pi + 1]
                sm.append((b0.lerp(b1, 0.25), t0.lerp(t1, 0.25)))
                sm.append((b0.lerp(b1, 0.75), t0.lerp(t1, 0.75)))
            sm.append(raw_pts[-1])
            raw_pts = sm

        me = bpy.data.meshes.new(f"SPRITE_TURNTABLE_TRAIL_{clip_name}_f{fi:03d}")
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        verts_pairs = []
        n_pts = len(raw_pts)
        base_lerp_start = float(trail_cfg.get("base_lerp_start", 0.30))
        base_lerp_age = float(trail_cfg.get("base_lerp_age", 0.62))
        for pi, (pb, pt) in enumerate(raw_pts):
            # u: 0 at newest (blade), 1 at oldest (tail)
            u = float(n_pts - 1 - pi) / float(max(1, n_pts - 1))
            # Slightly pull inner base outward along trail as it ages so it forms a sleek crescent
            lerp_base = pb.lerp(pt, base_lerp_start + base_lerp_age * u)
            vb = bm.verts.new(lerp_base)
            vt = bm.verts.new(pt)
            verts_pairs.append((vb, vt, u))

        for pi in range(len(verts_pairs) - 1):
            vb0, vt0, u0 = verts_pairs[pi]
            vb1, vt1, u1 = verts_pairs[pi + 1]
            face = bm.faces.new((vb0, vb1, vt1, vt0))
            for loop in face.loops:
                if loop.vert == vb0:
                    loop[uv_layer].uv = (u0, 0.0)
                elif loop.vert == vb1:
                    loop[uv_layer].uv = (u1, 0.0)
                elif loop.vert == vt1:
                    loop[uv_layer].uv = (u1, 1.0)
                elif loop.vert == vt0:
                    loop[uv_layer].uv = (u0, 1.0)
        bm.normal_update()
        bm.to_mesh(me)
        bm.free()
        me.materials.append(trail_mat)

        t_obj = bpy.data.objects.new(f"SPRITE_TURNTABLE_TRAIL_{clip_name}_f{fi:03d}", me)
        t_obj.parent = rot_root
        t_obj.hide_viewport = True
        t_obj.hide_render = True
        trail_col.objects.link(t_obj)
        trail_objs[fi] = t_obj

    return trail_objs


def setup_lighting_rig(scene, light_col, mode: str) -> None:
    if mode in {"flat", "toon3", "normal"}:
        if scene.world is None:
            scene.world = bpy.data.worlds.new("SPRITE_TURNTABLE_WORLD")
        scene.world.use_nodes = True
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs["Strength"].default_value = 0.0
        return

    # 3-point directional rig for lit / mix
    if scene.world is None:
        scene.world = bpy.data.worlds.new("SPRITE_TURNTABLE_WORLD")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.36, 0.37, 0.42, 1.0)
        bg.inputs["Strength"].default_value = 0.90

    def add_sun(name: str, direction: tuple[float, float, float], energy: float, color: tuple[float, float, float]):
        ldata = bpy.data.lights.new(name, type="SUN")
        ldata.energy = energy
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        d = Vector(direction).normalized()
        lobj.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        light_col.objects.link(lobj)

    add_sun("SPRITE_TURNTABLE_KEY", (-0.42, -0.62, 0.66), 2.8, (1.0, 0.96, 0.90))
    add_sun("SPRITE_TURNTABLE_FILL", (0.55, -0.45, 0.25), 0.95, (0.72, 0.80, 1.0))
    add_sun("SPRITE_TURNTABLE_RIM", (0.15, 0.80, 0.55), 1.35, (0.95, 0.92, 1.0))


def set_color_management(scene, pass_kind: str) -> None:
    vs = scene.view_settings
    if pass_kind == "normal":
        vs.view_transform = "Raw"
        vs.look = "None"
        vs.exposure = 0.0
        vs.gamma = 1.0
        scene.render.dither_intensity = 0.0
        scene.render.image_settings.color_depth = "16"
    else:
        vs.view_transform = "Standard"
        vs.look = "None"
        vs.exposure = 0.0
        vs.gamma = 1.0
        scene.render.dither_intensity = 0.0
        scene.render.image_settings.color_depth = "8"


def apply_materials(meshes: list, orig_mats: dict, mat_fn) -> None:
    for obj in meshes:
        orig_list = orig_mats[obj.name]
        for idx in range(len(obj.data.materials)):
            obj.data.materials[idx] = mat_fn(orig_list[idx])


def main() -> None:
    args = parse_args()
    job_path = Path(args.job).resolve()
    base_cfg_path = Path(__file__).resolve().parent / "defaults.json"
    cfg = deep_merge(
        json.loads(base_cfg_path.read_text(encoding="utf-8")),
        json.loads(job_path.read_text(encoding="utf-8")),
    )

    out_dir = Path(cfg["output_dir"]).resolve()
    raw_frames_dir = out_dir / "raw_frames"
    raw_frames_dir.mkdir(parents=True, exist_ok=True)

    char_path = Path(cfg["character_glb"]).resolve()
    if char_path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(char_path))
        scene = bpy.context.scene
        scene.render.engine = pick_eevee_engine()
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = 1
            if hasattr(scene.eevee, "use_taa_reprojection"):
                scene.eevee.use_taa_reprojection = False
            if hasattr(scene.eevee, "shadow_pool_size"):
                scene.eevee.shadow_pool_size = "128"
        scene.render.filter_size = 0.0
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.use_persistent_data = False

        char_col = ensure_collection("CHAR_COL")
        weapon_col = ensure_collection("WEAPON_COL")
        trail_col = ensure_collection("TRAIL_COL")
        vfx_col = ensure_collection("VFX_COL")
        cam_col = ensure_collection("CAM_COL")
        light_col = ensure_collection("LIGHT_COL")

        exclude_names = set(cfg.get("exclude_objects", ["Cube", "Review floor", "Stage floor", "Icosphere"]))
        char_objs = []
        for obj in list(bpy.context.scene.objects):
            if obj.type in {"CAMERA", "LIGHT"} or obj.name in exclude_names:
                obj.parent = None
                bpy.data.objects.remove(obj, do_unlink=True)
                continue
            if obj.type in {"ARMATURE", "MESH"} or obj.parent is not None:
                move_to_collection(obj, char_col)
                if obj.type in {"ARMATURE", "MESH"}:
                    char_objs.append(obj)
            else:
                obj.hide_render = True
                obj.hide_viewport = True
    else:
        clear_scene()
        scene = bpy.context.scene
        scene.render.engine = pick_eevee_engine()
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = 1
            if hasattr(scene.eevee, "use_taa_reprojection"):
                scene.eevee.use_taa_reprojection = False
            if hasattr(scene.eevee, "shadow_pool_size"):
                scene.eevee.shadow_pool_size = "128"
        scene.render.filter_size = 0.0
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.use_persistent_data = False

        char_col = ensure_collection("CHAR_COL")
        weapon_col = ensure_collection("WEAPON_COL")
        trail_col = ensure_collection("TRAIL_COL")
        vfx_col = ensure_collection("VFX_COL")
        cam_col = ensure_collection("CAM_COL")
        light_col = ensure_collection("LIGHT_COL")

        char_objs = import_model(char_path, char_col)
    arm_objs = [o for o in char_objs if o.type == "ARMATURE"]
    if not arm_objs:
        raise RuntimeError(f"No Armature found in {char_path}")
    arm_obj = arm_objs[0]
    char_meshes = [o for o in char_objs if o.type == "MESH"]

    # Optional fallback Base Color PNG injection if an imported GLB lost its texture links
    ov_tex_path = cfg.get("override_base_color_png")
    if ov_tex_path and Path(ov_tex_path).exists():
        ov_img = bpy.data.images.load(str(Path(ov_tex_path).resolve()), check_existing=True)
        for cobj in char_meshes:
            for mat in cobj.data.materials:
                if not mat or not mat.use_nodes or not mat.node_tree:
                    continue
                nt = mat.node_tree
                bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf and not bsdf.inputs["Base Color"].is_linked:
                    tex = nt.nodes.new("ShaderNodeTexImage")
                    tex.image = ov_img
                    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    # Match actions cleanly
    target_fps = float(cfg["motion"].get("fps", 12))
    clip_records = []
    for clip_cfg in cfg["motion"]["clips"]:
        act = match_action(clip_cfg)
        clip_records.append((clip_cfg, act))

    # Build rotation & alignment hierarchy
    rot_root = bpy.data.objects.new("SPRITE_TURNTABLE_ROT_ROOT", None)
    cam_col.objects.link(rot_root)
    inplace_root = bpy.data.objects.new("SPRITE_TURNTABLE_INPLACE_ROOT", None)
    inplace_root.parent = rot_root
    cam_col.objects.link(inplace_root)
    align_root = bpy.data.objects.new("SPRITE_TURNTABLE_CHAR_ALIGN", None)
    align_root.parent = inplace_root
    cam_col.objects.link(align_root)

    for obj in char_objs:
        if obj.parent is None:
            obj.parent = align_root

    # Activate idle clip at frame 0 to normalize character facing & height
    idle_cfg, idle_act = clip_records[0]
    assign_action(arm_obj, idle_act)
    idle_frames = sample_clip_frames(idle_act, scene, target_fps, idle_cfg)
    set_frame(scene, idle_frames[0])

    # Auto-orient front toward -Y using anatomical Toe - Foot horizontal forward vector
    toe_l = find_bone_name(arm_obj, ["mixamorig:LeftToeBase", "LeftToeBase", "toes.L", "toe.l"])
    foot_l = find_bone_name(arm_obj, ["mixamorig:LeftFoot", "LeftFoot", "foot.L", "ankle.l"])
    toe_r = find_bone_name(arm_obj, ["mixamorig:RightToeBase", "RightToeBase", "toes.R", "toe.r"])
    foot_r = find_bone_name(arm_obj, ["mixamorig:RightFoot", "RightFoot", "foot.R", "ankle.r"])
    fwd_vec = Vector((0.0, 0.0))
    if toe_l and foot_l:
        tl = arm_obj.matrix_world @ arm_obj.pose.bones[toe_l].matrix.translation
        fl = arm_obj.matrix_world @ arm_obj.pose.bones[foot_l].matrix.translation
        fwd_vec += Vector((tl.x - fl.x, tl.y - fl.y))
    if toe_r and foot_r:
        tr = arm_obj.matrix_world @ arm_obj.pose.bones[toe_r].matrix.translation
        fr = arm_obj.matrix_world @ arm_obj.pose.bones[foot_r].matrix.translation
        fwd_vec += Vector((tr.x - fr.x, tr.y - fr.y))
    if fwd_vec.length > 1e-4:
        cur_angle = math.atan2(fwd_vec.y, fwd_vec.x)
        rot_needed = -math.pi * 0.5 - cur_angle
        align_root.rotation_euler = (0.0, 0.0, rot_needed)
        bpy.context.view_layer.update()

    # Optional head_scale
    head_scale = float(cfg["model_prep"].get("head_scale", 1.0))
    if abs(head_scale - 1.0) > 1e-4:
        head_bone = find_bone_name(arm_obj, ["mixamorig:Head", "Head", "head"])
        if head_bone:
            arm_obj.pose.bones[head_bone].scale = (head_scale, head_scale, head_scale)
            bpy.context.view_layer.update()

    # Scale to target_height_m and ground feet Z=0 centered at XY=(0,0)
    bmin, bmax = eval_meshes_bbox(char_meshes)
    cur_h = max(0.05, bmax.z - bmin.z)
    target_h = float(cfg["model_prep"].get("target_height_m", 1.75))
    s_fac = target_h / cur_h
    align_root.scale = (s_fac, s_fac, s_fac)
    bpy.context.view_layer.update()

    bmin2, bmax2 = eval_meshes_bbox(char_meshes)
    cx = 0.5 * (bmin2.x + bmax2.x)
    cy = 0.5 * (bmin2.y + bmax2.y)
    align_root.location = (-cx, -cy, -bmin2.z)
    bpy.context.view_layer.update()

    hips_name = find_bone_name(arm_obj, ["mixamorig:Hips", "Hips", "hips", "pelvis"]) if cfg["model_prep"].get("in_place", True) else None

    # Prepare & attach weapon
    w_obj = None
    blade_base_local = Vector((0.0, 0.15, 0.0))
    blade_tip_local = Vector((0.0, 1.0, 0.0))
    w_cfg = cfg.get("weapon", {})
    if w_cfg.get("enabled", False) and w_cfg.get("mesh_path"):
        w_path = Path(w_cfg["mesh_path"]).resolve()
        w_obj, blade_base_local, blade_tip_local = prepare_weapon(w_path, weapon_col, w_cfg)
        attach_bone = find_bone_name(arm_obj, [w_cfg.get("attach_bone", "mixamorig:RightHand"), "RightHand", "hand.R", "wrist.r"])
        if not attach_bone:
            raise RuntimeError(f"Could not find attach_bone in armature: {[b.name for b in arm_obj.data.bones]}")
        attach_weapon_to_bone(w_obj, arm_obj, attach_bone, w_cfg)

    all_meshes = list(char_meshes) + ([w_obj] if w_obj else [])
    orig_mats = {}
    for obj in all_meshes:
        orig_mats[obj.name] = list(obj.data.materials)

    # Create orthographic camera on -Y looking toward +Y
    preset_name = cfg["framing"].get("camera_preset", "hd2d_20")
    preset_cfg = cfg["camera_presets"][preset_name]
    pitch_deg = float(cfg["framing"].get("pitch_deg_override", preset_cfg["pitch_deg"]))
    num_dirs = int(cfg["framing"].get("directions", preset_cfg["default_directions"]))
    directions = build_directions(preset_cfg, num_dirs)

    cam_data = bpy.data.cameras.new("SPRITE_TURNTABLE_CAM")
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("SPRITE_TURNTABLE_CAM", cam_data)
    cam_col.objects.link(cam_obj)
    scene.camera = cam_obj

    dist = 12.0
    pitch_rad = math.radians(pitch_deg)
    cam_target = Vector((0.0, 0.0, target_h * 0.5))
    cam_dir = Vector((0.0, -math.cos(pitch_rad), math.sin(pitch_rad))).normalized()
    cam_obj.location = cam_target + cam_dir * dist
    cam_obj.rotation_euler = (-cam_dir).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()

    # Optional --grip-check mode for quick visual weapon inspection before full bake
    if args.grip_check:
        lighting_cfg = cfg["lighting"]
        lighting_mode = lighting_cfg.get("lighting_mode", "mix")
        setup_lighting_rig(scene, light_col, lighting_mode)
        apply_materials(all_meshes, orig_mats, lambda m: make_variant_material(m, lighting_mode, lighting_cfg))
        set_color_management(scene, "color")
        scene.render.resolution_x = 512
        scene.render.resolution_y = 512
        cam_data.ortho_scale = 2.8
        walk_pair = [p for p in clip_records if "walk" in p[0]["name"].lower()]
        walk_cfg, walk_act = walk_pair[0] if walk_pair else clip_records[min(1, len(clip_records) - 1)]
        walk_frames = sample_clip_frames(walk_act, scene, target_fps, walk_cfg)
        cast_pair = [p for p in clip_records if any(k in p[0]["name"].lower() for k in ("slash", "cast", "attack"))]
        cast_cfg, cast_act = cast_pair[0] if cast_pair else clip_records[-1]
        cast_frames = sample_clip_frames(cast_act, scene, target_fps, cast_cfg)
        checks = [
            ("idle_front", idle_act, idle_frames[0], 0.0),
            ("idle_side", idle_act, idle_frames[0], -90.0),
            ("walk_mid_side", walk_act, walk_frames[len(walk_frames) // 2], -90.0),
            ("cast_gather_side", cast_act, cast_frames[max(0, int(round(0.30 * (len(cast_frames) - 1))))], -90.0),
            ("cast_release_front", cast_act, cast_frames[len(cast_frames) // 2], 0.0),
            ("cast_release_side", cast_act, cast_frames[len(cast_frames) // 2], -90.0),
        ]
        gc_dir = out_dir / "grip_check_frames"
        gc_dir.mkdir(parents=True, exist_ok=True)
        for cname, cact, cf, cyaw in checks:
            assign_action(arm_obj, cact)
            set_frame(scene, cf)
            inplace_root.location = (0.0, 0.0, 0.0)
            rot_root.rotation_euler = (0.0, 0.0, math.radians(cyaw))
            bpy.context.view_layer.update()
            scene.render.filepath = str(gc_dir / f"{cname}.png")
            bpy.ops.render.render(write_still=True)
        print(f"GRIP_CHECK_OK dir={gc_dir}")
        return

    # Precompute clip samples, baked Slash Trails & optional procedural Magic VFX
    trail_cfg = dict(w_cfg.get("slash_trail", {}))
    trail_cfg["fps"] = target_fps
    trail_mat = make_trail_material(trail_cfg)
    if cfg.get('magic_vfx', {}).get('enabled'):
        raise ValueError('Built-in magic VFX is not supported in this release.')

    clip_data = []
    for clip_cfg, act in clip_records:
        cname = clip_cfg["name"]
        assign_action(arm_obj, act)
        frames = sample_clip_frames(act, scene, target_fps, clip_cfg)
        trails = precompute_slash_trails(
            cname, frames, scene, arm_obj, hips_name,
            inplace_root, rot_root, w_obj, blade_base_local, blade_tip_local,
            trail_cfg, trail_col, trail_mat,
        )
        vfx_rot_objs, vfx_world_objs = {}, {}
        clip_data.append({
            "cfg": clip_cfg,
            "action": act,
            "frames": frames,
            "trails": trails,
            "vfx_rot_objs": vfx_rot_objs,
            "vfx_world_objs": vfx_world_objs,
        })

    # Shared Batch Framing across ALL clips, ALL frames, ALL directions
    min_cx, max_cx = float("inf"), float("-inf")
    min_cy, max_cy = float("inf"), float("-inf")
    cam_inv = cam_obj.matrix_world.inverted()

    for citem in clip_data:
        assign_action(arm_obj, citem["action"])
        hips_xy0 = Vector((0.0, 0.0))
        if hips_name:
            set_frame(scene, citem["frames"][0])
            inplace_root.location = (0.0, 0.0, 0.0)
            rot_root.rotation_euler = (0.0, 0.0, 0.0)
            bpy.context.view_layer.update()
            hw0 = arm_obj.matrix_world @ arm_obj.pose.bones[hips_name].matrix.translation
            hips_xy0 = Vector((hw0.x, hw0.y))

        for fi, fv in enumerate(citem["frames"]):
            set_frame(scene, fv)
            rot_root.rotation_euler = (0.0, 0.0, 0.0)
            if hips_name:
                inplace_root.location = (0.0, 0.0, 0.0)
                bpy.context.view_layer.update()
                hw = arm_obj.matrix_world @ arm_obj.pose.bones[hips_name].matrix.translation
                inplace_root.location = (hips_xy0.x - hw.x, hips_xy0.y - hw.y, 0.0)
            t_obj = citem["trails"].get(fi)
            if t_obj:
                t_obj.hide_viewport = False
                t_obj.hide_render = False
            vr_obj = citem["vfx_rot_objs"].get(fi)
            if vr_obj:
                vr_obj.hide_viewport = False
                vr_obj.hide_render = False
            vw_obj = citem["vfx_world_objs"].get(fi)
            if vw_obj:
                vw_obj.hide_viewport = False
                vw_obj.hide_render = False
            bpy.context.view_layer.update()

            eval_objs = list(all_meshes) + ([t_obj] if t_obj else []) + ([vr_obj] if vr_obj else [])
            rot_root.rotation_euler = (0.0, 0.0, 0.0)
            bpy.context.view_layer.update()
            b_lo, b_hi = eval_meshes_bbox(eval_objs)
            corners = [
                Vector((x, y, z))
                for x in (b_lo.x, b_hi.x)
                for y in (b_lo.y, b_hi.y)
                for z in (b_lo.z, b_hi.z)
            ]
            for d in directions:
                rmat = Matrix.Rotation(math.radians(d["yaw_deg"]), 4, "Z")
                for c in corners:
                    cl = cam_inv @ (rmat @ c)
                    min_cx = min(min_cx, cl.x)
                    max_cx = max(max_cx, cl.x)
                    min_cy = min(min_cy, cl.y)
                    max_cy = max(max_cy, cl.y)
            if vw_obj:
                w_lo, w_hi = eval_meshes_bbox([vw_obj])
                for wx in (w_lo.x, w_hi.x):
                    for wy in (w_lo.y, w_hi.y):
                        for wz in (w_lo.z, w_hi.z):
                            cl = cam_inv @ Vector((wx, wy, wz))
                            min_cx = min(min_cx, cl.x)
                            max_cx = max(max_cx, cl.x)
                            min_cy = min(min_cy, cl.y)
                            max_cy = max(max_cy, cl.y)
            if t_obj:
                t_obj.hide_viewport = True
                t_obj.hide_render = True
            if vr_obj:
                vr_obj.hide_viewport = True
                vr_obj.hide_render = True
            if vw_obj:
                vw_obj.hide_viewport = True
                vw_obj.hide_render = True

    cell_w, cell_h = int(cfg["framing"]["cell_size"][0]), int(cfg["framing"]["cell_size"][1])
    margin_px = float(cfg["framing"].get("outline_margin_px", 4))
    span_x = max(0.1, max_cx - min_cx)
    span_y = max(0.1, max_cy - min_cy)

    # Shift camera center onto batch midpoint
    mid_cx = 0.5 * (min_cx + max_cx)
    mid_cy = 0.5 * (min_cy + max_cy)
    cam_mat = cam_obj.matrix_world
    cam_right = cam_mat.to_3x3() @ Vector((1.0, 0.0, 0.0))
    cam_up = cam_mat.to_3x3() @ Vector((0.0, 1.0, 0.0))
    cam_obj.location = cam_obj.location + cam_right * mid_cx + cam_up * mid_cy
    bpy.context.view_layer.update()

    px_per_m_cfg = cfg["framing"].get("px_per_m", "auto_batch")
    if px_per_m_cfg == "auto_batch":
        usable_w = max(16.0, cell_w - 2.0 * margin_px)
        usable_h = max(16.0, cell_h - 2.0 * margin_px)
        aspect = float(cell_w) / float(cell_h)
        # In Blender ORTHO, ortho_scale corresponds to MAX(res_x, res_y)!
        if cell_w >= cell_h:
            req_w_scale = span_x * (float(cell_w) / usable_w)
            req_h_scale = span_y * (float(cell_h) / usable_h) * aspect
        else:
            req_w_scale = span_x * (float(cell_w) / usable_w) / aspect
            req_h_scale = span_y * (float(cell_h) / usable_h)
        ortho_scale = max(req_w_scale, req_h_scale)
        px_per_m = float(max(cell_w, cell_h)) / ortho_scale
    else:
        px_per_m = float(px_per_m_cfg)
        ortho_scale = float(max(cell_w, cell_h)) / px_per_m

    cam_data.ortho_scale = ortho_scale
    supersample = int(cfg["pixel_art"].get("supersample", 8))
    scene.render.resolution_x = cell_w * supersample
    scene.render.resolution_y = cell_h * supersample
    bpy.context.view_layer.update()

    # Exact fixed feet_point (world origin (0,0,0) inside the cell, using final aspect!)
    co_ndc = world_to_camera_view(scene, cam_obj, Vector((0.0, 0.0, 0.0)))
    feet_point = [int(round(co_ndc.x * cell_w)), int(round((1.0 - co_ndc.y) * cell_h))]

    lighting_cfg = cfg["lighting"]
    lighting_mode = lighting_cfg.get("lighting_mode", "mix")
    setup_lighting_rig(scene, light_col, lighting_mode)

    layers = list(cfg["export"].get("layers", ["full", "body_only", "weapon_only"]))
    export_normal = bool(cfg["export"].get("export_normal_map", True))

    # Helper to toggle collections/holdout
    vl_root = bpy.context.view_layer.layer_collection
    vl_char = vl_root.children["CHAR_COL"]
    vl_weap = vl_root.children["WEAPON_COL"]
    vl_trail = vl_root.children["TRAIL_COL"]
    vl_vfx = vl_root.children["VFX_COL"]

    normal_mat = make_normal_material()

    def render_pass(pass_name: str, is_normal: bool):
        pass_dir = raw_frames_dir / pass_name
        pass_dir.mkdir(parents=True, exist_ok=True)
        set_color_management(scene, "normal" if is_normal else "color")
        is_vfx_pass = pass_name in {"vfx_back", "vfx_front"}
        if is_normal:
            apply_materials(all_meshes, orig_mats, lambda _m: normal_mat)
            vl_char.holdout = False
            vl_weap.holdout = False
            vl_char.exclude = False
            vl_weap.exclude = False
            vl_trail.exclude = True
            vl_vfx.exclude = True
        elif is_vfx_pass:
            apply_materials(all_meshes, orig_mats, lambda m: make_variant_material(m, lighting_mode, lighting_cfg))
            if pass_name == "vfx_back":
                vl_char.holdout = False
                vl_weap.holdout = False
                vl_char.exclude = True
                vl_weap.exclude = True
            else:  # vfx_front: depth-occluded by character & weapon
                vl_char.exclude = False
                vl_weap.exclude = False
                vl_char.holdout = True
                vl_weap.holdout = True
            vl_trail.exclude = True
            vl_vfx.exclude = False
        else:
            apply_materials(all_meshes, orig_mats, lambda m: make_variant_material(m, lighting_mode, lighting_cfg))
            vl_weap.holdout = False
            if pass_name == "full":
                vl_char.holdout = False
                vl_char.exclude = False
                vl_weap.exclude = False
                vl_trail.exclude = False
                vl_vfx.exclude = True
            elif pass_name == "body_only":
                vl_char.holdout = False
                vl_char.exclude = False
                vl_weap.exclude = True
                vl_trail.exclude = True
                vl_vfx.exclude = True
            elif pass_name == "weapon_only":
                vl_char.exclude = False
                vl_char.holdout = True
                vl_weap.exclude = False
                vl_trail.exclude = False
                vl_vfx.exclude = True

        for citem in clip_data:
            cname = citem["cfg"]["name"]
            assign_action(arm_obj, citem["action"])
            hips_xy0 = Vector((0.0, 0.0))
            if hips_name:
                set_frame(scene, citem["frames"][0])
                inplace_root.location = (0.0, 0.0, 0.0)
                rot_root.rotation_euler = (0.0, 0.0, 0.0)
                bpy.context.view_layer.update()
                hw0 = arm_obj.matrix_world @ arm_obj.pose.bones[hips_name].matrix.translation
                hips_xy0 = Vector((hw0.x, hw0.y))

            for fi, fv in enumerate(citem["frames"]):
                set_frame(scene, fv)
                rot_root.rotation_euler = (0.0, 0.0, 0.0)
                if hips_name:
                    inplace_root.location = (0.0, 0.0, 0.0)
                    bpy.context.view_layer.update()
                    hw = arm_obj.matrix_world @ arm_obj.pose.bones[hips_name].matrix.translation
                    inplace_root.location = (hips_xy0.x - hw.x, hips_xy0.y - hw.y, 0.0)

                t_obj = citem["trails"].get(fi)
                if t_obj and not is_normal and not is_vfx_pass and pass_name != "body_only":
                    t_obj.hide_viewport = False
                    t_obj.hide_render = False
                vr_obj = citem["vfx_rot_objs"].get(fi)
                vw_obj = citem["vfx_world_objs"].get(fi)
                if is_vfx_pass:
                    if vr_obj:
                        vr_obj.hide_viewport = False
                        vr_obj.hide_render = False
                    if vw_obj:
                        vw_obj.hide_viewport = False
                        vw_obj.hide_render = False

                for d in directions:
                    rot_root.rotation_euler = (0.0, 0.0, math.radians(d["yaw_deg"]))
                    bpy.context.view_layer.update()
                    out_png = pass_dir / f"{cname}_d{d['index']:02d}_f{fi:03d}.png"
                    scene.render.filepath = str(out_png)
                    bpy.ops.render.render(write_still=True)

                if t_obj:
                    t_obj.hide_viewport = True
                    t_obj.hide_render = True
                if vr_obj:
                    vr_obj.hide_viewport = True
                    vr_obj.hide_render = True
                if vw_obj:
                    vw_obj.hide_viewport = True
                    vw_obj.hide_render = True

    for layer_name in layers:
        render_pass(layer_name, is_normal=False)
    if export_normal:
        render_pass("normal", is_normal=True)

    meta = {
        "character": cfg.get("character", char_path.stem),
        "camera_preset": preset_name,
        "pitch_deg": pitch_deg,
        "directions": directions,
        "cell_size": [cell_w, cell_h],
        "supersample": supersample,
        "ortho_scale": round(ortho_scale, 5),
        "px_per_m": round(px_per_m, 4),
        "feet_point": feet_point,
        "fps": target_fps,
        "lighting_mode": lighting_mode,
        "lighting_mix": lighting_cfg.get("lighting_mix", 0.35),
        "layers": layers,
        "export_normal_map": export_normal,
        "animations": [
            {
                "name": c["cfg"]["name"],
                "loop": bool(c["cfg"].get("loop", True)),
                "frames": len(c["frames"]),
                "trail_frames": sorted(list(c["trails"].keys())),
            }
            for c in clip_data
        ],
    }
    (out_dir / "batch_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"BAKE_OK ortho_scale={ortho_scale:.4f} px_per_m={px_per_m:.2f} feet_point={feet_point}")


if __name__ == "__main__":
    main()
