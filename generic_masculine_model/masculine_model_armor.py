"""
Armor for the masculine model: feminine_model_armor.py's ten pieces built
round his body and rig (they are cut and lofted from the skin and the bones,
so the same builders fit him). See that script for what each piece is.

Usage (on the working file; can be rerun, items= rebuilds only those):
  MODEL_DIR=generic_masculine_model generic_feminine_model/tools/run_in_blender.sh \
      generic_masculine_model/generic_masculine_model.blend masculine_model_armor LOG \
      [out.blend] [items=iron_helmet,steel_helmet]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FEMININE = os.path.join(os.path.dirname(HERE), "generic_feminine_model")
sys.path.insert(0, HERE)
if FEMININE not in sys.path:
    sys.path.append(FEMININE)
import feminine_model_armor as A     # noqa: E402


def main():
    A.main(prefix="masculine_model")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
