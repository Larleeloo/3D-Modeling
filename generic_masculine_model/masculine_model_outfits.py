"""
The outfits for the masculine model: feminine_model_outfits.py's pieces (hats,
eyewear, jewellery, coats, skirts, boots, bracers, the scale mail, the
leather armour, packs and wings) built round his body and rig - they are
cut, lofted and skinned from the skin and the bones, so the same builders
fit him. See that script for what each piece is.

Usage (on the working file; can be rerun, items= rebuilds only those):
  MODEL_DIR=generic_masculine_model generic_feminine_model/tools/run_in_blender.sh \
      generic_masculine_model/generic_masculine_model.blend masculine_model_outfits LOG \
      [out.blend] [items=top_hat,brass_goggles]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FEMININE = os.path.join(os.path.dirname(HERE), "generic_feminine_model")
sys.path.insert(0, HERE)
if FEMININE not in sys.path:
    sys.path.append(FEMININE)
import feminine_model_outfits as O     # noqa: E402


def main():
    O.main(prefix="masculine_model")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
