"""Capture hand edits made in Blender so every future build re-applies them.

Run with Blender (normally via tools/blender_runner.py capture):

    blender --background --factory-startup --python blender/capture_edits.py -- \
        --edited path/to/edited.blend [--base output/tiefling_rogue.blend] [--name face_edit_2]

--base must be the build you started editing from (the unedited .blend, same
vertex counts), so capture before rebuilding. The edits are written to
blender/assets/<name>.npz; add the name to HAND_EDITS in charlib/config.py
(the capture prints the line) and rebuild. See charlib/edits.py.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402  (also makes mathutils importable with the bpy module)

from charlib import config, edits  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edited", required=True, help="the .blend with your hand edits")
    ap.add_argument("--base", default=config.DEFAULT_BLEND, help="the unedited build it was made from")
    ap.add_argument("--name", default="", help="asset name (default: face_edit_<n>)")
    ap.add_argument("--no-symmetry", action="store_true",
                    help="keep left/right object moves as they are (default: average them)")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    print("Blender", bpy.app.version_string)
    name = args.name
    if not name:
        n = 1
        while os.path.exists(os.path.join(edits.ASSET_DIR, f"face_edit_{n}.npz")):
            n += 1
        name = f"face_edit_{n}"
    out = os.path.join(edits.ASSET_DIR, name + ".npz")
    meta = edits.capture(os.path.abspath(args.base), os.path.abspath(args.edited), out,
                         config.LEG_STRETCH, config.Z_CROWN, config.TORSO_LIFT,
                         symmetric=not args.no_symmetry)
    print(json.dumps({k: meta[k] for k in ("meshes", "objects", "notes")}, indent=2))
    print(f"wrote {out}")
    if name not in config.HAND_EDITS:
        print(f'add it to charlib/config.py:  HAND_EDITS = {config.HAND_EDITS + [name]!r}')


if __name__ == "__main__":
    main()
