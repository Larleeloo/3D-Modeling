"""
Keep the first version of the held-weapon states for A/B comparisons: every
state masculine_model_armed.py re-authors (masculine_model_states.REDONE) has
its action copied, as it stands, to Sprite_<State>_v1 (with a fake user, off
the NLA track) before the new one is written over Sprite_<State>. A copy that
is already there is left alone, so this can be rerun.

tools/ab_preview.py ... versions=v1,new plays the two side by side; the v1
cloth caches are in cloth_cache_v1/, and the v1 sheets the game shows in its
"classic" animation mode in Larson's Game's assets/animations_v1/.

Usage (on the working file, before masculine_model_armed.py):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_keep_v1.py -- [out.blend]
"""

import os
import sys
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_states as ST      # noqa: E402

SUFFIX = "_v1"


def log(*a):
    print("[keep_v1]", *a, flush=True)


def keep(states=None):
    made = []
    for name in states or ST.REDONE:
        src = bpy.data.actions.get(f"Sprite_{name.capitalize()}")
        dst = f"Sprite_{name.capitalize()}{SUFFIX}"
        if src is None or dst in bpy.data.actions:
            continue
        a = src.copy()
        a.name = dst
        a.use_fake_user = True
        made.append(dst)
    log(f"kept {len(made)} actions as {SUFFIX}: {', '.join(made) or 'none new'}")
    return made


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = next((a for a in argv if a.endswith(".blend")), None)
    keep()
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
