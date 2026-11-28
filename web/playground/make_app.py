"""The phone app demo's generated files, from the firmware (so the demo can't drift from the robot):
  firmware/duck/page.h      -> app.html            (the page as the duck serves it + a fetch shim: duck.js answers)
  firmware/duck/songs.h     -> assets/songs.json   [[name, [t, d, n, p, ...]], ...] (SONGS order)
  firmware/duck/quack_lpc.h -> assets/quack.json   {K: [QN][QP], G: [QN], F0: [QN]}
Usage: python3 make_app.py   (rerun after editing any of them)"""
import json
import re
from pathlib import Path

here = Path(__file__).parent
fw = here / "../../firmware/duck"

page = re.search(r'R"HTML\((.*)\)HTML"', (fw / "page.h").read_text(), re.S).group(1)
# same-origin iframe: the sim answers; no service worker (it would register at the site's root)
shim = "<script>window.fetch=(u,o)=>parent.duckFetch(String(u));Object.defineProperty(navigator,'serviceWorker',{value:undefined})</script>"
assert page.count("<script>") == 1
(here / "app.html").write_text(page.replace("<script>", shim + "<script>", 1))

(here / "assets").mkdir(exist_ok=True)   # also where export_web puts the models and nets
src = (fw / "songs.h").read_text()
notes = {m[1]: [int(x) for x in re.findall(r"\d+", m[2])]
         for m in re.finditer(r"static const SongNote (\w+)\[\] = \{(.*?)\};", src, re.S)}
table = re.search(r"SONGS\[\] = \{(.*?)\};", src, re.S).group(1)
songs = [[name, notes[arr]] for name, n, arr in re.findall(r'\{"(\w+)", (\d+), (\w+)\}', table)]
assert all(len(s[1]) % 4 == 0 for s in songs)
(here / "assets/songs.json").write_text(json.dumps(songs, separators=(",", ":")))

q = (fw / "quack_lpc.h").read_text()
arr = lambda name: [float(x) for x in re.findall(r"-?\d+\.\d+", re.search(name + r"\[QN\][^=]*= \{(.*?)\};", q, re.S).group(1))]
QN, QP = (int(re.search(rf"{k} = (\d+)", q).group(1)) for k in ("QN", "QP"))
K = arr("QK")
quack = {"K": [K[i * QP:(i + 1) * QP] for i in range(QN)], "G": arr("QG"), "F0": arr("QF0")}
assert len(K) == QN * QP and len(quack["G"]) == QN == len(quack["F0"])
(here / "assets/quack.json").write_text(json.dumps(quack))
print(f"app.html, {len(songs)} songs, quack {QN}x{QP}")
