"""
Author states with feminine_model_armed (or masculine_model_armed: PREFIX;
module=staff: feminine_model_staff) into the open file - without saving it -
and preview them (tools/ab_preview):

  tools/run_in_blender.sh /tmp/work.blend armed_preview /tmp/ap.log \\
      /tmp/axe.png states=axe_idle,axe_attack versions=v1,new step=2 views=side:se,side:e
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_DIR", os.path.dirname(HERE))
PREFIX = os.environ.get("PREFIX", "feminine_model")
sys.path.insert(0, MODEL)
sys.path.insert(0, HERE)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    o = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    AR = importlib.import_module(f"{PREFIX}_{o.get('module', 'armed')}")
    AR.run(o["states"].split(","), None)
    import ab_preview
    ab_preview.main()
