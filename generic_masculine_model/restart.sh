#!/bin/bash
# restart.sh [states=...] [items=...] [max=3] [renders=2]
#
# The feminine model's pipeline (../generic_feminine_model/tools/restart.sh,
# its README says how it works) set up for the masculine model: his scripts
# (PREFIX=masculine_model), his working file, his own pass cache and logs,
# and his sheets written to Larson's Game's assets/sprites_masculine/. Starts
# whatever of the cloth bakes and the scheduler is not running, detached -
# run it again after a container restart.
HERE=$(cd "$(dirname "$0")" && pwd)
export MODEL_DIR="$HERE" PREFIX=masculine_model
export BLEND=${BLEND:-$HERE/generic_masculine_model.blend}
export GAME=${GAME:-$(cd "$HERE/../.." && pwd)/Larsons-Game/assets/sprites_masculine}
export WORK=${WORK:-$HOME/pixel_work_masculine}
mkdir -p "$GAME" "$WORK"
exec "$HERE/../generic_feminine_model/tools/restart.sh" "$@"
