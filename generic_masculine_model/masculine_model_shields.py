"""
The shields for the masculine model: feminine_model_shields.py's eleven
(shield_shapes.py's shapes), each placed where his round shield is on his
left forearm (moved onto him by masculine_model_transfer.py), so they fit him
as the round shield does. See that script for what each one is.

Usage (on the working file; can be rerun, items= rebuilds only those):
  MODEL_DIR=generic_masculine_model generic_feminine_model/tools/run_in_blender.sh \\
      generic_masculine_model/generic_masculine_model.blend masculine_model_shields LOG \\
      [out.blend] [items=buckler,kite_shield]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FEMININE = os.path.join(os.path.dirname(HERE), "generic_feminine_model")
sys.path.insert(0, HERE)
if FEMININE not in sys.path:
    sys.path.append(FEMININE)
import feminine_model_shields as SH     # noqa: E402


def main():
    SH.main(prefix="masculine_model")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
