#!/usr/bin/env python3
"""Launch the Blender build / screenshot scripts (used by the IntelliJ run configs).

Usage:
    python tools/blender_runner.py build   [--quick] [--seed N] [--no-props]
    python tools/blender_runner.py render  [--engine eevee|workbench|cycles] [--quick] [--only LIST]
    python tools/blender_runner.py all     [--quick] [--engine ...]      (build, then render)
    python tools/blender_runner.py open                                   (open the .blend in Blender)
    python tools/blender_runner.py check                                  (show which Blender is used)

Blender is located in this order:
    1. --blender PATH
    2. environment variable BLENDER_EXE (or BLENDER_PATH / BLENDER)
    3. first line of tools/blender_path.txt (git-ignored, create it yourself)
    4. `blender` on PATH
    5. common install folders (Windows Program Files / Steam, macOS /Applications, Linux /opt, snap)
Use --bpy to run with the `bpy` pip module in the current interpreter instead
(`pip install bpy`, needs the matching Python version, e.g. 3.11 for bpy 4.2).

Only the Python standard library is used, so any Python 3.8+ interpreter works.
"""
import argparse
import glob
import os
import platform
import re
import shutil
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD_SCRIPT = os.path.join(REPO, "blender", "build_character.py")
RENDER_SCRIPT = os.path.join(REPO, "blender", "render_feedback.py")
CAPTURE_SCRIPT = os.path.join(REPO, "blender", "capture_edits.py")
DEFAULT_BLEND = os.path.join(REPO, "output", "tiefling_rogue.blend")
PATH_FILE = os.path.join(REPO, "tools", "blender_path.txt")
MIN_VERSION = (4, 2)


def _version_key(path):
    nums = re.findall(r"(\d+)\.(\d+)", path)
    return tuple(int(x) for x in nums[-1]) if nums else (0, 0)


def candidate_paths():
    system = platform.system()
    home = os.path.expanduser("~")
    pats = []
    if system == "Windows":
        for base in filter(None, [os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                                  os.environ.get("ProgramW6432"), r"C:\Program Files"]):
            pats.append(os.path.join(base, "Blender Foundation", "Blender*", "blender.exe"))
            pats.append(os.path.join(base, "Steam", "steamapps", "common", "Blender", "blender.exe"))
        local = os.environ.get("LOCALAPPDATA")
        if local:
            pats.append(os.path.join(local, "Programs", "Blender Foundation", "Blender*", "blender.exe"))
    elif system == "Darwin":
        pats += ["/Applications/Blender*.app/Contents/MacOS/Blender",
                 os.path.join(home, "Applications", "Blender*.app", "Contents", "MacOS", "Blender"),
                 os.path.join(home, "Library", "Application Support", "Steam", "steamapps", "common",
                              "Blender", "Blender.app", "Contents", "MacOS", "Blender")]
    else:
        pats += ["/snap/bin/blender", "/usr/bin/blender", "/usr/local/bin/blender", "/opt/blender*/blender",
                 os.path.join(home, "blender*", "blender"), os.path.join(home, "Applications", "blender*", "blender"),
                 os.path.join(home, ".steam", "steam", "steamapps", "common", "Blender", "blender")]
    found = []
    for pat in pats:
        found += sorted(glob.glob(pat), key=_version_key, reverse=True)
    return found


def find_blender(explicit=None):
    if explicit:
        return explicit
    for var in ("BLENDER_EXE", "BLENDER_PATH", "BLENDER"):
        if os.environ.get(var):
            return os.environ[var]
    if os.path.isfile(PATH_FILE):
        with open(PATH_FILE, encoding="utf-8") as fh:
            line = fh.readline().strip().strip('"')
            if line:
                return line
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    for p in candidate_paths():
        if os.path.isfile(p):
            return p
    return None


def blender_version(exe):
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, ""
    m = re.search(r"Blender (\d+)\.(\d+)(?:\.(\d+))?", out)
    if not m:
        return None, out
    return (int(m.group(1)), int(m.group(2))), out.splitlines()[0]


def run_script(args, script, script_args):
    if args.bpy:
        cmd = [sys.executable, script, "--"] + script_args
    else:
        exe = find_blender(args.blender)
        if not exe or not os.path.exists(exe):
            sys.exit("Blender not found. Set BLENDER_EXE, write the path into tools/blender_path.txt, "
                     "pass --blender PATH, or use --bpy (see README.md).")
        cmd = [exe, "--background", "--factory-startup", "--python-exit-code", "1",
               "--python", script, "--"] + script_args
    print(">>", " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    return subprocess.call(cmd, cwd=REPO, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "render", "all", "open", "check", "capture"])
    ap.add_argument("--blender", help="path to the Blender executable")
    ap.add_argument("--bpy", action="store_true", help="use the bpy pip module in this interpreter")
    ap.add_argument("--blend", default=DEFAULT_BLEND, help="the .blend to build / render / open")
    ap.add_argument("--quick", action="store_true", help="fast, lower quality build and renders")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-props", action="store_true")
    ap.add_argument("--engine", default="eevee", choices=["eevee", "workbench", "cycles"])
    ap.add_argument("--only", default="", help="subset of screenshot groups, e.g. turnaround,face")
    ap.add_argument("--out", default=os.path.join(REPO, "output", "screenshots"), help="screenshot folder")
    ap.add_argument("--edited", help="capture: the .blend you edited by hand (compared with --blend)")
    ap.add_argument("--name", default="", help="capture: asset name, e.g. face_edit_2")
    args = ap.parse_args()

    if args.command == "check":
        exe = find_blender(args.blender)
        print("Blender executable:", exe or "NOT FOUND")
        if exe:
            ver, line = blender_version(exe)
            print(line or "could not read version")
            if ver and ver < MIN_VERSION:
                print(f"WARNING: Blender {ver[0]}.{ver[1]} is older than the tested {MIN_VERSION[0]}.{MIN_VERSION[1]}")
        return 0 if exe else 1

    if args.command == "open":
        exe = find_blender(args.blender)
        if not exe:
            sys.exit("Blender not found (see --help).")
        if not os.path.isfile(args.blend):
            sys.exit(f"{args.blend} does not exist yet - run the build first.")
        subprocess.Popen([exe, args.blend], cwd=REPO)
        return 0

    if args.command == "capture":
        if not args.edited:
            sys.exit("capture needs --edited PATH (your edited .blend); --blend is the unedited build.")
        cap_args = ["--edited", os.path.abspath(args.edited), "--base", os.path.abspath(args.blend)]
        if args.name:
            cap_args += ["--name", args.name]
        return run_script(args, CAPTURE_SCRIPT, cap_args)

    build_args = ["--out", args.blend, "--seed", str(args.seed)]
    if args.quick:
        build_args.append("--quick")
    if args.no_props:
        build_args.append("--no-props")
    render_args = ["--blend", args.blend, "--engine", args.engine, "--out", args.out]
    if args.quick:
        render_args.append("--quick")
    if args.only:
        render_args += ["--only", args.only]

    if args.command in ("build", "all"):
        code = run_script(args, BUILD_SCRIPT, build_args)
        if code != 0:
            print(f"build failed with exit code {code}")
            return code
    if args.command in ("render", "all"):
        if not os.path.isfile(args.blend):
            sys.exit(f"{args.blend} does not exist yet - run the build first.")
        code = run_script(args, RENDER_SCRIPT, render_args)
        if code != 0:
            print(f"render failed with exit code {code}")
            return code
        print("Screenshots:", args.out)
        print("Upload", os.path.join(args.out, "00_feedback_sheet.png"), "(plus any close-ups) for review.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
