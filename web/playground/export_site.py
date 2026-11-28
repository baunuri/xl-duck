"""Copy the playground to the website (baunuri.com/xlduck/sim/): the code, the phone app demo, and only the robot's two
networks (walk_robot, stand_robot) with their models. index.html gets the visitor styling (sticks, push pad and reset;
the dev controls stay in the DOM, hidden). node_modules there is a trimmed copy of the few files the page loads.
Usage: python3 make_app.py && python3 export_site.py <website>/xlduck/sim"""
import json
import shutil
import sys
from pathlib import Path

here, dest = Path(__file__).parent, Path(sys.argv[1]).expanduser()
POLICIES = ["walk_robot", "stand_robot"]
SITE_CSS = """  /* baunuri.com copy: visitors get the sticks, the push pad and reset; the dev controls stay in the DOM (main.js wires them) but hidden */
  #hud, #stats, #pose, #pose.open, #ctl > :not(#resetBtn) { display: none; }
  #hud:has(#err:not(:empty)) { display: block; }
  #ctl, #ctl[class] { display: block; left: auto; right: 10px; padding: 0; background: none; border: 0; }
  #resetBtn { padding: 6px 14px; }
  body::before { content: "Loading the simulator…"; position: absolute; inset: 0; display: grid; place-items: center; z-index: -1; color: var(--dim); }
"""
WORDS = [('<div class="lbl">vx / turn</div>', '<div class="lbl">walk / turn</div>'), ("<span>shove</span>", "<span>push</span>"),
         ("WS / sticks vx · QE turn · AD sideways · IJKL head · arrows shove · Backspace reset · drag to orbit",
          "W S walk · Q E turn · A D sideways · I J K L head · arrows push · Backspace reset · drag to look around")]

html = (here / "index.html").read_text()
html = html.replace("</style>", SITE_CSS + "</style>", 1)
for a, b in WORDS:
    assert a in html, a
    html = html.replace(a, b)
(dest / "index.html").write_text(html)
for f in ["main.js", "sim.js", "duck.js", "voice.js", "app.html"]:
    shutil.copy(here / f, dest / f)

cfg = json.loads((here / "assets/playground.json").read_text())
cfg["policies"] = {t: cfg["policies"][t] for t in POLICIES}
fams = {p["family"] for p in cfg["policies"].values()}
cfg["models"] = {f: m for f, m in cfg["models"].items() if f in fams}
files = [p["file"] for p in cfg["policies"].values()] + [m["file"] for m in cfg["models"].values()]
files += ["robot_vis.json", "robot_vis.bin", "songs.json", "quack.json"]
shutil.rmtree(dest / "assets")
(dest / "assets").mkdir()
for f in files:
    shutil.copy(here / "assets" / f, dest / "assets" / f)
(dest / "assets/playground.json").write_text(json.dumps(cfg, indent=1))
print(f"{dest}: {len(files) + 1} assets, {', '.join(POLICIES)} on {', '.join(sorted(fams))}")
