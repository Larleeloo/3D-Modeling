"""
Author the felling chop (feminine_model_chop; masculine: PREFIX) into the open
file - without saving it - stand a trunk where the bit strikes, and preview it
(tools/ab_preview, its options after the output's):

  tools/run_in_blender.sh generic_feminine_model.blend chop_preview /tmp/cp.log \\
      /tmp/chop.png states=axe_chop step=2 views=side:se,side:e [trunk=0.28]
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_DIR", os.path.dirname(HERE))
PREFIX = os.environ.get("PREFIX", "feminine_model")
sys.path.insert(0, MODEL)
sys.path.insert(0, HERE)


def main():
    import bpy
    argv = sys.argv[sys.argv.index("--") + 1:]
    o = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    CH = importlib.import_module(f"{PREFIX}_chop")
    SA = CH.SA
    acts = CH.run([CH.NAME], None)
    arm = bpy.data.objects[SA.ARM_NAME]
    p = CH.bite_point(arm, acts[CH.NAME], CH.BITE + 1)
    r = float(o.get("trunk", 0.28))
    k = 1.0 / SA.METRES_PER_UNIT
    root = arm.matrix_world.translation
    # the trunk's axis: beyond the bite by its radius, straight ahead (-y)
    ahead = p[1] + r
    bpy.ops.mesh.primitive_cylinder_add(radius=r * k, depth=2.4 * k,
                                        location=(root.x + p[0] * k, root.y - ahead * k, root.z + 1.2 * k))
    t = bpy.context.active_object
    t.name = "ChopTrunk"
    mat = bpy.data.materials.new("ChopBark")
    mat.diffuse_color = (0.25, 0.15, 0.08, 1.0)
    t.data.materials.append(mat)
    print(f"[chop] trunk axis {ahead:.2f} m ahead of her, radius {r:.2f} m", flush=True)
    sys.argv = [a if not a.startswith("show=") else a for a in sys.argv]
    if not any(a.startswith("show=") for a in sys.argv):
        sys.argv.append("show=ChopTrunk")
    import ab_preview
    ab_preview.main()
