"""
The long part of making the game's pixel art, run unattended and resumable:
the cloth bakes, then every item's passes rendered
(feminine_model_pixel_passes.py) and drawn (feminine_model_pixel_art.py) as
soon as its passes - and those of everything it is cut against, and of its
left-handed twin - are in. What is done is read from the files each time, so
after a container restart (which stops every process) it picks up where it
was: a bake skips the caches that are whole, a render the views whose passes
are saved, a draw the states whose sheets are all there.

Run with the bpy module's Python (it imports the model's scripts):

  $BPY tools/pipeline.py status [states=...] [items=...]
  $BPY tools/pipeline.py bake   [states=...] [workers=4]   # starts the bakes, returns
  $BPY tools/pipeline.py run    [states=...] [items=...] [max=3] [renders=2]

or tools/restart.sh [states=...], which starts whichever of the bakes and the
scheduler is not running - the thing to run after a restart.

  states=   the states to make (default: every state in feminine_model_states.TABLE;
            redone: feminine_model_states.REDONE, the re-authored ones; a
            stance's name - staff, wand, mace, dagger - all its states, as
            feminine_model_states.STANCE_STATES: states=wand,mace)
  items=    slot/item keys, slots or item names (default: every item of feminine_model_sprites.ITEMS)
  max=      heavy processes at once (renders, draws and bakes all count)
  renders=  renders at once (they grow to about 4 GB each; the rest of max goes to draws)
  threads=  Cycles threads a render uses (default 1; fewer, wider renders use less memory)
  rgroup=   items to a render process (default 1; with packed renders a few
            items together share each frame's picture: fewer, bigger renders)

Settings (environment): MODEL_DIR (the scripts' folder, default the one above
tools/), PREFIX (their names' prefix, default feminine_model), BLEND (the
working file), GAME (Larson's Game's assets/sprites, default beside this
repository), WORK (logs, default /tmp/pixel_work), CACHE (the passes, default
$WORK/pxcache - keep one cache for a model: the drawing's colour labels and
variants are sampled from the first six states' passes in it), BPY (default
/opt/bpy52/bin/python).

Why it is built this way (tools/README.md has the rest):
  * memory: a render holds the whole blend and grows to ~4 GB (hair, cloth);
    a draw to ~3.5 GB; a bake to ~2 GB. The container's limit is ~14 GB and
    the kernel kills the biggest process past it. A killed render loses only
    the state it was on; it is simply started again;
  * a draw of an item needs the passes of the items that can stand in front
    of it (feminine_model_sprites.holdout_items) and of its twin (the other
    hand's sword, the other hip's scabbard: the left-handed sheets are drawn
    from the twin's passes);
  * items cut against the same things are drawn together, up to six to a
    process, so those things are loaded once; a group still waiting for some
    of its renders only takes a slot nothing else can use;
  * the cloth-dependent items (a garment, or anything cut against one) render
    only once every bake of the asked-for states is whole.
"""

import importlib
import os
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_DIR", os.path.dirname(HERE))
PREFIX = os.environ.get("PREFIX", "feminine_model")
BLEND = os.environ.get("BLEND", os.path.join(MODEL, "generic_feminine_model.blend"))
GAME = os.environ.get("GAME", os.path.normpath(os.path.join(MODEL, "..", "..", "Larsons-Game", "assets",
                                                            "sprites")))
WORK = os.environ.get("WORK", "/tmp/pixel_work")
CACHE = os.environ.get("CACHE", os.path.join(WORK, "pxcache"))
BPY = os.environ.get("BPY", "/opt/bpy52/bin/python")
RUN = os.path.join(HERE, "run_in_blender.sh")
sys.path.insert(0, MODEL)
ST = importlib.import_module(f"{PREFIX}_states")
S = importlib.import_module(f"{PREFIX}_sprites")
PA = importlib.import_module(f"{PREFIX}_pixel_art")
CB = importlib.import_module(f"{PREFIX}_cloth_bake")

PASS_VIEWS = [tuple(v) for v in S.all_views()]                 # 8 + 8 + 2 (top: s and se)
SHEET_VIEWS = [(e, d) for e in ("side", "middle", "top") for d in ("s", "se", "e", "ne", "n", "nw", "w", "sw")]
SUFFIXES = ("_px128", "_px128_lh", "_px64", "_px64_lh")
NEED = {"render": 4000, "draw": 3800, "bake": 2200}             # MB a job may grow to
GROUP = 6


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def options(argv):
    o = dict(a.split("=", 1) for a in argv if "=" in a)
    states = o["states"].split(",") if "states" in o else [r[0] for r in ST.TABLE]
    if states == ["redone"]:
        states = list(ST.REDONE)
    # a stance's name for all its states (staff, wand, mace, dagger)
    states = [s for g in states for s in ST.STANCE_STATES.get(g, [g])]
    want = o["items"].split(",") if "items" in o else None
    keys = [k for k in S.ITEMS if want is None or k in want or k.split("/")[0] in want or k.split("/")[1] in want]
    # what the others are cut against first, then their twins, then the rest
    refs = [k for k in S.REFERENCE.values() if k in keys]
    twins = [PA.twin(k, list(S.ITEMS)) for k in refs]
    order = refs + [t for t in twins if t in keys and t not in refs]
    order += [k for k in keys if k not in order]
    return o, states, order


def states_of(k, states):
    return [s for s in states if ST.renders(k, s)]


def holds(k):
    return [h for h in S.holdout_items(k) if h in S.ITEMS]


def cloth_dep(k):
    obs = set(S.ITEMS[k]["objects"])
    for h in holds(k):
        obs |= set(S.ITEMS[h]["objects"])
    return bool(obs & S.CLOTH)


def passes_done(k, states):
    return all(os.path.exists(os.path.join(CACHE, k, f"{s}_{e}_{d}.npz"))
               for s in states_of(k, states) for e, d in PASS_VIEWS)


def sheets_missing(k, states):
    """The states of k whose sheets are not all drawn: any sheet missing, or
    the newest sheet cut off mid-write (a draw killed while saving)."""
    slot, item = k.split("/")
    missing, newest, newest_t = [], None, 0.0
    for st in states_of(k, states):
        whole = True
        for suf in SUFFIXES:
            for e, d in SHEET_VIEWS:
                path = os.path.join(GAME, slot, item + suf, f"{st}_{e}_{d}.png")
                try:
                    t = os.path.getmtime(path)
                except OSError:
                    whole = False
                    continue
                if t > newest_t:
                    newest, newest_t = (path, st), t
        if not whole:
            missing.append(st)
    if newest and newest[1] not in missing:
        with open(newest[0], "rb") as fh:
            fh.seek(max(0, os.path.getsize(newest[0]) - 12))
            if not fh.read().endswith(b"IEND\xaeB`\x82"):
                missing.append(newest[1])
    return [st for st in states_of(k, states) if st in missing]


def cloth_missing(states):
    """(garment, state) caches not there whole."""
    out = []
    for g in CB.ORDER:
        for s in states:
            if not CB.baked(os.path.join(MODEL, CB.CACHE_DIR, f"{g}_{s}.pc2"), s):
                out.append((g, s))
    return out


def procs():
    return subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()


def heavy_count():
    # (not this scheduler, which runs under the same Python)
    return sum(1 for line in procs() if line.startswith(BPY) and "pipeline.py" not in line)


def render_count():
    return sum(1 for line in procs() if line.startswith(f"{BPY} -c") and f"{PREFIX}_pixel_passes" in line)


def bakes_running():
    return any(line.startswith(f"{BPY} -c") and f"{PREFIX}_cloth_bake" in line for line in procs())


def running_elsewhere(k, kind):
    for line in procs():
        if not line.startswith(BPY):
            continue
        if kind == "render" and f"{PREFIX}_pixel_passes" not in line:
            continue
        if kind == "draw" and f"{PREFIX}_pixel_art.py" not in line:
            continue
        for a in line.split():
            a = a.strip("',[]")
            if a.startswith("items=") and k in a[6:].split(","):
                return True
    return False


def mem_available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


# ------------------------------------------------------------------ commands
def status(argv):
    _o, states, keys = options(argv)
    cm = cloth_missing(states)
    print(f"cloth: {len(CB.ORDER) * len(states) - len(cm)} of {len(CB.ORDER) * len(states)} caches whole"
          + (f"; missing e.g. {cm[:4]}" if cm else ""))
    drawn = [k for k in keys if not sheets_missing(k, states)]
    rendered = [k for k in keys if passes_done(k, states) and k not in drawn]
    todo = [k for k in keys if not passes_done(k, states)]
    print(f"items: {len(drawn)} drawn, {len(rendered)} rendered and waiting to be drawn, {len(todo)} to render")
    if rendered:
        print("  waiting to draw:", ", ".join(rendered))
    if todo:
        print("  to render:", ", ".join(todo))


def bake(argv):
    o, states, _keys = options(argv)
    if bakes_running():
        log("bakes already running")
        return
    missing = cloth_missing(states)
    if not missing:
        log("every cache is whole")
        return
    # each state's cost: simulated frames (loops run four cycles, one-shots a second of preroll)
    todo = sorted({s for _g, s in missing})
    cost = {s: ST.frames(s) * CB.LOOP_CYCLES if ST.STATE[s]["loops"] else ST.frames(s) + CB.PREROLL
            for s in todo}
    n = max(1, min(int(o.get("workers", 4)), len(todo)))
    groups, load = [[] for _ in range(n)], [0] * n
    for s in sorted(todo, key=lambda s: -cost[s]):
        i = load.index(min(load))
        groups[i].append(s)
        load[i] += cost[s]
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    for i, g in enumerate(groups):
        lg = os.path.join(WORK, "logs", f"bake{i + 1}.log")
        subprocess.Popen(["bash", RUN, BLEND, f"{PREFIX}_cloth_bake", lg, f"states={','.join(g)}", "resume"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        log(f"bake {i + 1}: {len(g)} states -> {lg}")
        time.sleep(20)


def run(argv):
    o, states, keys = options(argv)
    MAX = int(o.get("max", os.environ.get("MAX", 3)))
    MAX_RENDERS = int(o.get("renders", os.environ.get("MAX_RENDERS", 2)))
    RGROUP = int(o.get("rgroup", os.environ.get("RGROUP", 1)))
    RTHREADS = int(o.get("threads", os.environ.get("RTHREADS", 1)))
    for d in ("logs/render", "logs/draw"):
        os.makedirs(os.path.join(WORK, d), exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)

    def start(kind, items):
        name = "+".join(k.replace("/", "__") for k in items)[:120]
        if kind == "draw":
            todo = {st for k in items for st in sheets_missing(k, states)}
            sts = ",".join(s for s in states if s in todo)
            cmd = [BPY, os.path.join(MODEL, f"{PREFIX}_pixel_art.py"), CACHE, GAME, f"items={','.join(items)}",
                   f"states={sts}", f"palette={os.path.join(MODEL, 'pixel_palette.json')}", "pin"]
            out = open(os.path.join(WORK, "logs", "draw", name + ".log"), "w")
        else:
            sts = ",".join(s for s in states if any(ST.renders(k, s) for k in items))
            cmd = ["bash", RUN, BLEND, f"{PREFIX}_pixel_passes", os.path.join(WORK, "logs", "render", name + ".log"),
                   CACHE, f"items={','.join(items)}", f"states={sts}", f"threads={RTHREADS}", "packed"]
            out = subprocess.DEVNULL
        log("start", kind, ",".join(items))
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, cwd=WORK)

    running, failed, tries = {}, set(), {}

    def busy(kind, k):
        return any(j[0] == kind and k in j[1] for j in running) or running_elsewhere(k, kind)

    while True:
        for job, p in list(running.items()):
            if p.poll() is not None:
                kind, items = job
                log("done", kind, ",".join(items), "exit", p.returncode)
                del running[job]
                if p.returncode != 0:
                    # (killed for memory, most likely: tried again, up to three times)
                    for k in items:
                        tries[kind, k] = tries.get((kind, k), 0) + 1
                        if tries[kind, k] >= 3:
                            failed.add((kind, k))
        baked = not cloth_missing(states)
        ready, waiting = {}, {}
        for k in keys:
            if ("draw", k) in failed or busy("draw", k) or not sheets_missing(k, states):
                continue
            hold = tuple(holds(k))
            tw = PA.twin(k, list(S.ITEMS))
            deps = (k,) + hold + ((tw,) + tuple(holds(tw)) if tw != k else ())
            # (what is not being made in this run and is drawn already is read
            # from its sheets by the drawing: it needs no passes)
            if all(passes_done(d, states) or (d not in keys and not sheets_missing(d, states)) for d in deps):
                ready.setdefault(hold, []).append(k)
            else:
                waiting[hold] = waiting.get(hold, 0) + 1
        pend = []
        for k in keys:
            if passes_done(k, states) or ("render", k) in failed or busy("render", k):
                continue
            if cloth_dep(k) and not baked:
                continue
            pend.append(k)
        # (packed renders draw several items' views in one picture a frame:
        # rgroup= items to a process share its renders)
        renders = [("render", tuple(pend[i:i + RGROUP])) for i in range(0, len(pend), RGROUP)]
        todo, later = [], []
        for hold, ks in ready.items():
            for i in range(0, len(ks), GROUP):
                chunk = tuple(ks[i:i + GROUP])
                full = len(chunk) == GROUP or not waiting.get(hold) or not renders
                (todo if full else later).append(("draw", chunk))
        todo += renders + later
        if not running and not todo and (baked or not bakes_running()):
            break
        for job in todo:
            if heavy_count() >= MAX:
                break
            if job[0] == "render" and render_count() >= MAX_RENDERS:
                continue
            if mem_available() < NEED[job[0]] + 800:
                break
            running[job] = start(*job)
            time.sleep(15)
        time.sleep(30)
    left = [k for k in keys if sheets_missing(k, states)]
    log("finished;", "failed:", sorted(failed), "; not drawn:", left)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"status": status, "bake": bake, "run": run}[cmd](sys.argv[2:])
