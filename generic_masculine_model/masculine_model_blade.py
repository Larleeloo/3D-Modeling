"""
The sword alone's states and the axe's crouched sweep back to its first
version, in the working file - both kept as the first version:

* Sprite_Blade_<state> (masculine_model_states.BLADE): a copy of
  Sprite_<State>_v1, the first version of the sword stance's move, laid on
  the Sprite_States NLA track where masculine_model_states.timeline() puts it.
  The second version holds the shield up; with no shield (the sword alone)
  the game plays these instead;
* Sprite_Axe_crouch_attack: its first version again (from
  Sprite_Axe_crouch_attack_v1, which goes); the second is kept, off the
  track, as Sprite_Axe_crouch_attack_v2.

Their cloth caches are the first version's too: cloth_cache/<garment>_blade_
<state>.pc2 are copies of cloth_cache_v1/<garment>_<state>.pc2, and the
axe's crouched sweep's caches go back from cloth_cache_v1/ to cloth_cache/.
Rerunning it changes nothing more.

Usage (on the working file, after masculine_model_armed.py):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_blade.py -- generic_masculine_model.blend
"""

import os
import shutil
import sys
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_states as ST              # noqa: E402
import masculine_model_sprite_actions as SA      # noqa: E402
import masculine_model_cloth_bake as CB          # noqa: E402

KEPT = "axe_crouch_attack"


def log(*a):
    print("[blade]", *a, flush=True)


def action(name, suffix=""):
    return f"Sprite_{name.capitalize()}{suffix}"


def caches():
    """The first version's cloth caches where these states read theirs."""
    v1, live = os.path.join(HERE, "cloth_cache_v1"), os.path.join(HERE, "cloth_cache")
    copied = moved = 0
    for garment in CB.ORDER:
        for blade, state in ST.BLADE.items():
            src, dst = os.path.join(v1, f"{garment}_{state}.pc2"), os.path.join(live, f"{garment}_{blade}.pc2")
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
                copied += 1
        src = os.path.join(v1, f"{garment}_{KEPT}.pc2")
        if os.path.exists(src):
            shutil.move(src, os.path.join(live, f"{garment}_{KEPT}.pc2"))
            moved += 1
    log(f"cloth caches: {copied} copied for the sword alone, {moved} of {KEPT} back from cloth_cache_v1")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = next((a for a in argv if a.endswith(".blend")), None)
    acts = bpy.data.actions
    made = []
    for blade, state in ST.BLADE.items():
        if acts.get(action(blade)) is not None:
            continue
        src = acts.get(action(state, "_v1"))
        if src is None:
            raise RuntimeError(f"no {action(state, '_v1')}: run masculine_model_armed.py first (it keeps it)")
        a = src.copy()
        a.name = action(blade)
        a.use_fake_user = True
        made.append(a.name)
    log(f"{len(made)} actions of the sword alone: {', '.join(made) or 'none new'}")
    # the axe's crouched sweep: the first version again
    first = acts.get(action(KEPT, "_v1"))
    if first is not None:
        second = acts[action(KEPT)]
        second.name = action(KEPT, "_v2")
        second.use_fake_user = True
        again = first.copy()
        again.name = action(KEPT)
        again.use_fake_user = True
        arm = bpy.data.objects[SA.ARM_NAME]
        for t in arm.animation_data.nla_tracks:
            for s in t.strips:
                if s.action == second:
                    s.action = again
        acts.remove(first)
        log(f"{action(KEPT)}: the first version again; the second kept as {second.name}")
    # on the track
    arm = bpy.data.objects[SA.ARM_NAME]
    tr = arm.animation_data.nla_tracks.get(SA.NLA_TRACK)
    have = {s.name for s in tr.strips}
    sc = bpy.context.scene
    for name, frames, loops, start in ST.timeline():
        if name in ST.BLADE and action(name) not in have:
            st = tr.strips.new(action(name), start, acts[action(name)])
            st.action_frame_start = 1
            st.action_frame_end = frames + (1 if loops else 0)
            st.extrapolation = 'NOTHING'
            st.blend_type = 'REPLACE'
    sc.frame_end = max(s + n - 1 for _name, n, _l, s in ST.timeline())
    log(f"NLA track {SA.NLA_TRACK}: {len(tr.strips)} strips, scene to frame {sc.frame_end}")
    caches()
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
