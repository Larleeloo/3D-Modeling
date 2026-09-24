"""Cross-section radius at stations along the arm, as a % of the rest pose.
Turns 'the limb disappears' into a number and says exactly where."""
import bpy, sys, math
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
frames = [int(x) for x in argv[0].split(",")] if argv else [1, 18, 23, 31, 39, 46, 56]

arm = bpy.data.objects["Armature.001"]
mesh = bpy.data.objects["tripo_node_bae24199"]
A = arm.matrix_world.inverted() @ mesh.matrix_world
rest = [A @ v.co for v in mesh.data.vertices]
gidx = {g.index: g.name for g in mesh.vertex_groups}

md = next((m for m in mesh.modifiers if m.type == 'ARMATURE'), None)
print("armature modifier preserve_volume:",
      getattr(md, "use_deform_preserve_volume", None))
print("bones present:", [b.name for b in arm.data.bones if "twist" in b.name.lower()])

SIDES = ("Left", "Right")
# station name -> (bone whose length parameterises it, t along that bone)
def stations(side):
    a = arm.data.bones[f"mixamorig:{side}Arm"]
    f = arm.data.bones[f"mixamorig:{side}ForeArm"]
    return [
        ("shoulder ", a, 0.12), ("upper-mid", a, 0.50), ("elbow    ", a, 0.95),
        ("fore-low ", f, 0.20), ("fore-mid ", f, 0.50), ("fore-high", f, 0.80),
        ("wrist    ", f, 0.98),
    ]


want = {}
for side in SIDES:
    want[side] = {f"mixamorig:{side}Arm", f"mixamorig:{side}ForeArm",
                  f"mixamorig:{side}Hand", f"twist_fore.{side[0]}",
                  f"twist_upper.{side[0]}"}

# pick a ring of verts around each station in the rest pose
rings = {}
for side in SIDES:
    for name, bone, t in stations(side):
        c = bone.head_local.lerp(bone.tail_local, t)
        axis = (bone.tail_local - bone.head_local).normalized()
        sel = []
        for v in mesh.data.vertices:
            if not v.groups:
                continue
            dom = max(v.groups, key=lambda g: g.weight)
            if gidx.get(dom.group) not in want[side]:
                continue
            d = rest[v.index] - c
            if abs(d.dot(axis)) < 0.9:
                sel.append(v.index)
        if len(sel) >= 6:
            r0 = float(np.mean([(rest[i] - c - axis * (rest[i] - c).dot(axis)).length
                                for i in sel]))
            rings[(side, name)] = (sel, r0, bone.name, t)

sc = bpy.context.scene
res = {k: [] for k in rings}
for f in frames:
    sc.frame_set(f)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    for (side, name), (sel, r0, bname, t) in rings.items():
        pb = arm.pose.bones[bname]
        c = pb.head.lerp(pb.tail, t)
        axis = (pb.tail - pb.head).normalized()
        rs = []
        for i in sel:
            p = A @ me.vertices[i].co
            d = p - c
            rs.append((d - axis * d.dot(axis)).length)
        res[(side, name)].append(float(np.mean(rs)) / r0)
    ev.to_mesh_clear()

print(f"\nradius as % of rest   frames {frames}")
for side in SIDES:
    print(f"  --- {side}")
    for name, bone, t in stations(side):
        k = (side, name)
        if k not in res:
            continue
        vals = res[k]
        flag = "  <-- COLLAPSE" if min(vals) < 0.55 else ("  <- pinch" if min(vals) < 0.75 else "")
        print(f"    {name}  " + " ".join(f"{v*100:5.0f}" for v in vals)
              + f"   worst {min(vals)*100:5.1f}%{flag}")
print("=== DONE ===")
