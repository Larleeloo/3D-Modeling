"""
The game's sprite states for the masculine model: the feminine model's table
(feminine_model_states.py), not a copy of it - both bodies have the same 56
states with the same frames, stances, speeds and fallbacks, which Larson's
Game (its AnimState) follows for either.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HERS = os.path.normpath(os.path.join(HERE, "..", "generic_feminine_model"))
if HERS not in sys.path:
    sys.path.append(HERS)

import feminine_model_states as _ST     # noqa: E402

for _k in dir(_ST):
    if not _k.startswith("__"):
        globals()[_k] = getattr(_ST, _k)
