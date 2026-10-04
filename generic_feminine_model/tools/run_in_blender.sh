#!/bin/bash
# run_in_blender.sh BLEND MODULE LOG [args...]
#
# Open BLEND and run MODULE.main() (a script of this model's folder, without
# .py) with args after "--", as the scripts expect when Blender runs them;
# everything printed goes to LOG, which ends with "=== DONE ===" and
# "exit <status>" when the module finished. Uses the bpy module's Python
# ($BPY, default /opt/bpy52/bin/python); MODEL_DIR is the scripts' folder
# (default: the one above this tools folder).
#
#   tools/run_in_blender.sh generic_feminine_model.blend feminine_model_moves /tmp/moves.log \
#       generic_feminine_model.blend states=axe_jump
B=$(realpath "$1"); M=$2; LOG=$(realpath -m "$3"); shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=${MODEL_DIR:-$(dirname "$HERE")}
BPY=${BPY:-/opt/bpy52/bin/python}
mkdir -p "$(dirname "$LOG")"
ARGS=$(python3 -c "import sys; print(repr(['blender', '--'] + sys.argv[1:]))" "$@")
cd "$MODEL_DIR"
"$BPY" -c "
import sys
import bpy
bpy.ops.wm.open_mainfile(filepath='$B')
sys.argv = $ARGS
sys.path.insert(0, '$MODEL_DIR')
sys.path.insert(0, '$HERE')
import $M as MOD
MOD.main()
print('=== DONE ===')
" > "$LOG" 2>&1
echo "exit $?" >> "$LOG"
