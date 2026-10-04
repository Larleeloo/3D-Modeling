"""
The feminine model's rig conventions, springs and face poses, for the
masculine model's rig.

His rig is hers re-jointed at his joints (masculine_model_transfer.py): the
same bones, the same rest frames, the same face rig. So the helpers her
actions use from her build scripts - the rest-pose body frame and the jump's
keys (feminine_model_jump_build), the springs, the face rig's poses
(feminine_model_face_rig) - work on his rig as they are; they are imported
from her folder rather than copied, with the object names pointed at his
body, and with his own soft tissue: the jiggle bones she has on her breasts,
seat and belly are kept (every rig has them, the weights use them) but are
stiffer and move much less on him.

  import masculine_model_rig as B      # in place of feminine_model_jump_build
  from masculine_model_rig import FR   # in place of feminine_model_face_rig
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HERS = os.path.normpath(os.path.join(HERE, "..", "generic_feminine_model"))
if HERS not in sys.path:
    sys.path.append(HERS)

import feminine_model_jump_build as _B      # noqa: E402
import feminine_model_face_rig as FR        # noqa: E402

ARM_NAME = "Armature.001"
MESH_NAME = "tripo_node_f83c536a"
_B.ARM_NAME = ARM_NAME
_B.MESH_NAME = MESH_NAME

# his soft tissue: (name, parent, region, radius, cap, freq, zeta, along, gain)
# as hers, with stiffer springs (higher frequency, more damping) and far less gain
_SOFTER = {"jig_breast.L": (7.5, 0.60, 0.25), "jig_breast.R": (7.3, 0.61, 0.25),
           "jig_glute.L": (7.0, 0.45, 0.55), "jig_glute.R": (6.8, 0.46, 0.55),
           "jig_belly": (5.5, 0.60, 0.25)}
_B.JIGGLE = [j[:5] + _SOFTER[j[0]][:2] + (j[7], _SOFTER[j[0]][2]) for j in _B.JIGGLE]

# everything else as hers
for _k in dir(_B):
    if not _k.startswith("__") and _k not in globals():
        globals()[_k] = getattr(_B, _k)
JIGGLE = _B.JIGGLE
