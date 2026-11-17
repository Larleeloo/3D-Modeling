"""
The skin his garments cover, cut out of the body where it is held out:
feminine_model_cover.py's masks (Cover_<object>, switched on by
masculine_model_sprites.setup_visibility) made on his body and his garments.
See that script for how the covered skin is found.

Usage (after the garments are built; can be rerun, items= redoes only those):
  MODEL_DIR=generic_masculine_model generic_feminine_model/tools/run_in_blender.sh \
      generic_masculine_model/generic_masculine_model.blend masculine_model_cover LOG \
      [out.blend] [items=shirt/robe,pants/pleated_skirt]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FEMININE = os.path.join(os.path.dirname(HERE), "generic_feminine_model")
sys.path.insert(0, HERE)
if FEMININE not in sys.path:
    sys.path.append(FEMININE)
import feminine_model_cover as C     # noqa: E402


def main():
    C.main(prefix="masculine_model")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
