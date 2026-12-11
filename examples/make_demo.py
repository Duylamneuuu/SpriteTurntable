# SPDX-License-Identifier: GPL-3.0-or-later
"""Make an original, rigid-skinned sample and a short pose loop in Blender."""
import sys
from mathutils import Vector
import bpy

args = sys.argv[sys.argv.index("--") + 1:]
output, variant = args
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 24
rig_data = bpy.data.armatures.new("Sample skeleton")
rig = bpy.data.objects.new("Sample rig", rig_data)
bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
root = rig_data.edit_bones.new("Base")
root.head, root.tail = (0, 0, 0), (0, 0, .62)
head = rig_data.edit_bones.new("Beacon")
head.head, head.tail, head.parent = (0, 0, .62), (0, 0, 1.1), root
bpy.ops.object.mode_set(mode="OBJECT")

def part(name, location, dimensions, tint, bone):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mat = bpy.data.materials.new(name + " paint")
    mat.diffuse_color = (*tint, 1)
    mat.use_nodes = True
    mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*tint, 1)
    obj.data.materials.append(mat)
    obj.parent = rig
    group = obj.vertex_groups.new(name=bone)
    group.add(list(range(len(obj.data.vertices))), 1, "REPLACE")
    mod = obj.modifiers.new("Sample skin", "ARMATURE")
    mod.object = rig

main, trim = ((.06,.35,.32),(.95,.65,.13)) if variant == "beacon" else ((.22,.13,.43),(.19,.75,.89))
wide = .56 if variant == "beacon" else .85
part("Base shell", (0,0,.34), (wide,.42,.56), main, "Base")
for x in (-wide*.32, wide*.32):
    part("Foot", (x,-.06,.08), (.17,.46,.16), trim, "Base")
part("Top housing", (0,0,.89), (wide*.76,.38,.46), trim, "Beacon")
part("Front lens",(.06,-.235,.89),(.22,.09,.24),(.92,.86,.58),"Beacon")
part("Side tab",(-wide*.51,.025,.43),(.18,.19,.29),trim,"Base")
p = rig.pose.bones["Beacon"]
p.rotation_mode = "XYZ"
for frame, tilt in [(1,-.19),(5,.22),(9,-.19)]:
    p.rotation_euler = (.07,0,tilt)
    p.keyframe_insert("rotation_euler", frame=frame)
rig.animation_data.action.name = "idle"
rig.animation_data.action.use_fake_user = True
bpy.context.scene.frame_set(1)
if output.lower().endswith(".glb"):
    bpy.ops.export_scene.gltf(filepath=output, export_format="GLB",
                             export_animations=True, export_animation_mode="ACTIONS")
else:
    bpy.ops.wm.save_as_mainfile(filepath=output)
