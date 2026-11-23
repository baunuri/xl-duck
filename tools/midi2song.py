"""MIDI (and Humdrum **kern: the chorales) files -> firmware/drive/songs.h: every note as (start ms, length ms, MIDI
note, part), merged across tracks and sorted, for the firmware's music player (sndTask). Parts (MIDI tracks, **kern
spines) are ranked by their average pitch, 0 = the highest (the tune): the player gives each its own timbre. Each piece moves by whole octaves so its middle note sits in
C5..B5 (music-box register: the speaker has nothing under ~300 Hz). Standard MIDI only, stdlib only.
usage: python3 tools/midi2song.py music/*.mid music/chorales/*.krn [file.mid@2 = twice as fast: some files are
marked half tempo]"""
import os, re, struct, sys


def notes(path):
    d = open(path, "rb").read()
    assert d[:4] == b"MThd", f"{path}: not a MIDI file"
    _, ntrk, div = struct.unpack(">HHH", d[8:14])
    assert not div & 0x8000, "SMPTE time not supported"
    i, events = 14, []                      # (tick, kind, a, b): kind 0 tempo (us/beat), 1 note on, 2 note off
    for trk in range(ntrk):
        assert d[i:i + 4] == b"MTrk"
        n = struct.unpack(">I", d[i + 4:i + 8])[0]
        j, end, tick, status = i + 8, i + 8 + n, 0, 0
        while j < end:
            v = 0
            while True:                     # delta time: variable length
                c = d[j]; j += 1; v = v << 7 | c & 0x7F
                if not c & 0x80: break
            tick += v
            if d[j] & 0x80:
                st = d[j]; j += 1
                if st < 0xF0: status = st     # running status: only channel messages set it
            else: st = status
            if st == 0xFF:                  # meta
                typ, ln = d[j], d[j + 1]; j += 2
                if typ == 0x51: events.append((tick, 0, int.from_bytes(d[j:j + 3], "big"), 0))
                j += ln
            elif st in (0xF0, 0xF7):        # sysex
                ln = d[j]; j += 1 + ln
            else:
                hi, a = st & 0xF0, d[j]
                b = d[j + 1] if hi not in (0xC0, 0xD0) else 0
                j += 1 if hi in (0xC0, 0xD0) else 2
                if hi == 0x90 and b: events.append((tick, 1, a, trk))
                elif hi == 0x80 or hi == 0x90: events.append((tick, 2, a, trk))
        i = end
    events.sort(key=lambda e: (e[0], e[1] != 0, e[1] == 1))   # tempo first, then offs before ons at the same tick
    ms, last, tempo, on, out = 0.0, 0, 500000, {}, []
    for tick, kind, a, trk in events:
        ms += (tick - last) * tempo / div / 1000; last = tick
        if kind == 0: tempo = a
        elif kind == 1: on.setdefault((a, trk), []).append(ms)
        elif on.get((a, trk)): t0 = on[(a, trk)].pop(0); out.append((round(t0), max(20, round(ms - t0)), a, trk))
    return rank(sorted(out))


def rank(ns):                               # part -> 0 for the highest on average, 1 next, ...
    avg = {p: sum(n for _, _, n, q in ns if q == p) / sum(1 for *_, q in ns if q == p) for p in {x[3] for x in ns}}
    order = {p: i for i, p in enumerate(sorted(avg, key=lambda p: -avg[p]))}
    return [(t, d, n, order[p]) for t, d, n, p in ns]


def krn_notes(path, bpm=72, hold=1.0):
    """**kern without spine splits (Sapp's chorales): repeats expanded (*>[A,A,B]), ties joined, fermatas (;)
    held `hold` beats longer with everything after them waiting. ponytail: no *^ / *v, no grace notes"""
    sections, order, cur = {}, None, None
    for ln in open(path, encoding="utf-8", errors="replace").read().splitlines():
        t0 = ln.split("\t")[0]
        if not ln.strip() or t0.startswith("!") or t0.startswith("="): continue
        if t0.startswith("*>["): order = t0[3:-1].split(","); continue
        if t0.startswith("*>") and not t0.startswith("*>norep"): cur = t0[2:]; continue
        if t0.startswith("*"): continue
        sections.setdefault(cur, []).append(ln.split("\t"))
    rows = [r for sec in (order or list(sections)) for r in sections[sec]]
    nsp = len(rows[0])
    T = off = 0.0; pend = None; ends = [0.0] * nsp; last = [None] * nsp; out = []
    for row in rows:
        if pend is not None and T >= pend - 1e-9: off += hold; pend = None
        for k, x in enumerate(row):
            if x == ".": continue
            for sub in x.split(" "):
                if "q" in sub: continue
                m = re.match(r"\[?(\d+)(\.*)", sub)
                num, dots = int(m.group(1)), len(m.group(2))
                dur = (4 / num if num else 8) * (2 - 0.5 ** dots)
                ends[k] = T + dur
                if "r" in sub: last[k] = None; continue
                pm = re.search(r"([a-gA-G])\1*(#+|-+|n)?", sub)
                letters, acc = pm.group(0).rstrip("#-n"), pm.group(2) or ""
                octv = 3 + len(letters) if letters[0].islower() else 4 - len(letters)
                note = 12 * (octv + 1) + "c d ef g a b".index(letters[0].lower()) + acc.count("#") - acc.count("-")
                fer = hold if ";" in sub else 0
                if fer: pend = max(pend or 0, T + dur)
                if ("]" in sub or "_" in sub) and last[k] is not None: out[last[k]][1] = T + off + dur + fer - out[last[k]][0]
                else: out.append([T + off, dur + fer, note, k]); last[k] = len(out) - 1
        later = [e for e in ends if e > T + 1e-9]
        if later: T = min(later)
    ms = 60000 / bpm
    return rank(sorted((round(t * ms), round(d * ms), n, k) for t, d, n, k in out))


def to_box(ns, speed=1.0):                  # octave shift to C5..B5 (median), tempo
    med = sorted(x[2] for x in ns)[len(ns) // 2]
    sh = 12 * ((72 - med + 11) // 12) if med < 72 else -12 * ((med - 72) // 12)
    return [(round(t / speed), round(d / speed), n + sh, p) for t, d, n, p in ns]


def demo():                                 # one note, C4 at 120 bpm for a beat: (0 ms, 500 ms, 60)
    trk = bytes([0, 0xFF, 0x51, 3, 0x07, 0xA1, 0x20, 0, 0x90, 60, 100, 0x83, 0x60, 0x80, 60, 0, 0, 0xFF, 0x2F, 0])
    p = "/tmp/_midi2song_demo.mid"
    open(p, "wb").write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(trk)) + trk)
    assert notes(p) == [(0, 500, 60, 0)], notes(p)
    k = "/tmp/_midi2song_demo.krn"           # c4 crotchet, tied d4 crotchets, fermata e4 half; 2 voices
    open(k, "w").write("**kern\t**kern\n*>A\t*>A\n4C\t4c\n4D\t[4d\n=1\t=1\n2E;\t4d]\n.\t4e;\n4F\t4f\n*-\t*-\n")
    assert krn_notes(k, bpm=60) == [(0, 1000, 48, 1), (0, 1000, 60, 0), (1000, 1000, 50, 1), (1000, 2000, 62, 0),
                                    (2000, 3000, 52, 1), (3000, 2000, 64, 0), (5000, 1000, 53, 1), (5000, 1000, 65, 0)], krn_notes(k, bpm=60)
    assert to_box([(0, 500, 60, 0)], 2) == [(0, 250, 72, 0)] and to_box([(0, 1, 90, 0)]) == [(0, 1, 78, 0)]


if __name__ == "__main__":
    demo()
    h = "// generated by tools/midi2song.py (from theobot-65x67) from music/: see music/README.md: don't edit\n#pragma once\n"
    h += "struct SongNote { uint32_t t; uint16_t d; uint8_t n, p; };   // p: part, 0 = the highest\nstruct Song { const char* name; int n; const SongNote* notes; };\n"
    names = []
    speeds = {a.split("@")[0]: float(a.split("@")[1]) for a in sys.argv[1:] if "@" in a}
    for p in sorted({a.split("@")[0] for a in sys.argv[1:]}):
        name = os.path.splitext(os.path.basename(p))[0].replace("-", "_")
        ns = to_box(krn_notes(p) if p.endswith(".krn") else notes(p), speeds.get(p, 1.0))
        names.append((name, len(ns)))
        h += f"static const SongNote M_{name}[] = {{" + ",".join(f"{{{t},{d},{n},{min(p, 3)}}}" for t, d, n, p in ns) + "};\n"
        print(f"{name}: {len(ns)} notes, {ns[-1][0] / 1000:.0f} s")
    h += "static const Song SONGS[] = {" + ", ".join(f'{{"{n}", {k}, M_{n}}}' for n, k in names) + "};\n"
    h += f"static const int N_SONGS = {len(names)};\n"
    open(os.path.join(os.path.dirname(__file__), "../firmware/duck/songs.h"), "w").write(h)
