#!/usr/bin/env python3
"""
viewer.py - generate a viewer.html that places comparison sheets of different
generations and/or algorithms side by side.

Expected layout for each generation (the one produced by distance.py):
    <root>/comparisons/C<XX>/<interp_mode>/NNN_<slug>.png
    <root>/distance_stats/stats_<interp_mode>_C<XX>.csv      (optional)

Sheets are paired by <slug>, i.e. by file name without the numeric NNN_ prefix
(the prefix may change from run to run, the slug does not). The algorithm code
inside the slug is ignored, so sheets of different algorithms can be paired too.

Each argument is a set of sheets to compare. It may point at any of these levels:
    <root>                              every comparisons/C<XX>/<interp_mode>
    <root>/comparisons                  same
    <root>/comparisons/C<XX>            every <interp_mode> of that algorithm
    <root>/comparisons/C<XX>/<interp>   one single set of sheets

Examples (run from the folder that contains the roots, paths are relative):
    python viewer.py genA/comparisons/C01 genA/comparisons/C02   # algorithm vs algorithm
    python viewer.py genA/comparisons/C01 genB/comparisons/C01   # generation vs generation
    python viewer.py genA genB --algorithm 01 --interp encoded-slerp
    python -m http.server 8000 --bind 127.0.0.1      # then: ssh -L 8000:localhost:8000 ...
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote

LABELS = ("A_vs_C", "M_vs_C", "M_vs_A", "DC_vs_A", "DC_vs_C", "DA_vs_C", "DA_vs_A")
SHOWN = LABELS[1:]  # A_vs_C does not depend on the generation

# M_<criminal>_<accomplice>_C<XX>_<...>: the algorithm code follows the two subject ids
ALGO_RE = re.compile(r"^(M_[^_]+_[^_]+)_C\d{2}_")
LOOSE_RE = re.compile(r"^(M_[^_]+_[^_]+)_CXX_.*_(\d+)$")


def slug(morph, pose):
    """Same rule as compare_view.export_sheets (including the 80-character truncation)."""
    return re.sub(r"[^\w\-]+", "_", f"{morph}_{pose}").strip("_")[:80] or "entry"


def pair_key(key, loose=False):
    """
    Pairing key: the algorithm code is replaced by CXX (same length, so truncation is
    unaffected). With loose=True only criminal, accomplice and pose are kept, which
    pairs sheets whose part after the algorithm code differs between generations.
    """
    key = ALGO_RE.sub(r"\1_CXX_", key)
    if loose:
        m = LOOSE_RE.match(key)
        if m:  # if the pose was cut off by the truncation, keep the full key
            key = f"{m[1]}_{m[2]}"
    return key


def find_generations(path, algo, interp):
    """Return the sets of sheets (one per comparisons/C<XX>/<interp> folder) found under path."""
    p = Path(path)
    if any(p.glob("*.png")):
        dirs = [p]
    elif p.name == "comparisons":
        dirs = p.glob("C*/*")
    elif re.fullmatch(r"C\d{2}", p.name):
        dirs = p.glob("*")
    else:
        dirs = p.glob("comparisons/C*/*")

    gens = []
    for d in sorted(dirs):
        d = Path(os.path.abspath(d))
        if not d.is_dir() or not re.fullmatch(r"C\d{2}", d.parent.name):
            continue
        if algo and d.parent.name != f"C{algo}":
            continue
        if interp and d.name != interp:
            continue
        gens.append({"root": d.parents[2], "algo": d.parent.name, "interp": d.name, "dir": d})
    return gens


def read_stats(gen, loose):
    f = gen["root"] / "distance_stats" / f"stats_{gen['interp']}_{gen['algo']}.csv"
    out = {}
    if not f.is_file():
        return out
    with open(f, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            st = {}
            for lab in LABELS:
                d = row.get(f"{lab}_distance", "")
                if d != "":
                    st[lab] = [round(float(d), 4), row.get(f"{lab}_verified") == "True"]
            out[pair_key(slug(row["morph"], row["pose"]), loose)] = st
    return out


PAGE = """<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Confronto generazioni</title>
<style>
  :root {
    --bg: #16181a; --panel: #1f2326; --line: #2e3438;
    --text: #e6e8ea; --muted: #8c949b;
    --ok: #6fcf97; --ko: #eb6b6b; --diff: #f2c14e;
    color-scheme: dark;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { position: sticky; top: 0; z-index: 5; background: var(--panel);
           border-bottom: 1px solid var(--line); padding: 10px 16px;
           display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; }
  #title { flex: 1 1 100%; margin: 0; font-size: 15px; font-weight: 600;
           overflow-wrap: anywhere; }
  header input[type=search] { background: var(--bg); color: var(--text);
           border: 1px solid var(--line); border-radius: 4px; padding: 6px 8px;
           min-width: 14em; font: inherit; }
  header label { color: var(--muted); display: flex; gap: 6px; align-items: center; }
  button { background: var(--bg); color: var(--text); border: 1px solid var(--line);
           border-radius: 4px; padding: 6px 12px; font: inherit; cursor: pointer; }
  button:hover { border-color: var(--muted); }
  :focus-visible { outline: 2px solid var(--diff); outline-offset: 2px; }
  #count { font-variant-numeric: tabular-nums; min-width: 6em; text-align: center; }
  .hint { color: var(--muted); font-size: 13px; margin-left: auto; }
  main { padding: 12px 16px 40px; }
  figure { margin: 0 0 18px; overflow-x: auto; }
  figcaption { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: baseline;
               padding: 4px 0 6px; }
  .gen { font-weight: 600; margin-right: 6px; }
  .chip { font-size: 12.5px; font-variant-numeric: tabular-nums; padding: 1px 6px;
          border: 1px solid transparent; border-radius: 3px; background: var(--panel); }
  .chip.ok { color: var(--ok); } .chip.ko { color: var(--ko); }
  .chip.diff { border-color: var(--diff); }
  img { display: block; max-width: 100%; height: auto; cursor: zoom-in; }
  img.full { max-width: none; cursor: zoom-out; }
  .missing { color: var(--muted); padding: 24px 0; }
  @media (prefers-reduced-motion: no-preference) { html { scroll-behavior: auto; } }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <button id="prev" title="Precedente (freccia sinistra)">Precedente</button>
  <span id="count"></span>
  <button id="next" title="Successivo (freccia destra)">Successivo</button>
  <input id="q" type="search" placeholder="Cerca per soggetto o morph" aria-label="Cerca">
  <label title="Mostra solo i casi in cui le generazioni danno un verified diverso">
    <input id="diff" type="checkbox"> Solo discordanti</label>
  <span class="hint">Frecce: naviga. /: cerca. Clic sull'immagine: dimensione reale.
    Bordo giallo: verified diverso tra generazioni.</span>
</header>
<main id="main"></main>
<script>
const D = __DATA__;
const E = D.entries;
const $ = s => document.querySelector(s);
let list = E.map((_, i) => i), pos = 0;

for (const e of E) {
  e.diff = new Set();
  for (const lab of D.shown) {
    const vals = new Set(e.st.filter(s => s && s[lab]).map(s => s[lab][1]));
    if (vals.size > 1) e.diff.add(lab);
  }
}

function preload(p) {
  if (p < 0 || p >= list.length) return;
  for (const src of E[list[p]].img) if (src) new Image().src = src;
}

function render() {
  const main = $("#main");
  main.replaceChildren();
  $("#count").textContent = list.length ? `${pos + 1} / ${list.length}` : "0 / 0";
  if (!list.length) {
    $("#title").textContent = "";
    main.textContent = "Nessun risultato. Cambia la ricerca o disattiva il filtro.";
    return;
  }
  const e = E[list[pos]];
  $("#title").textContent = e.key;
  D.gens.forEach((g, gi) => {
    const fig = document.createElement("figure");
    const cap = document.createElement("figcaption");
    const name = document.createElement("span");
    name.className = "gen"; name.textContent = g;
    cap.append(name);
    const st = e.st[gi];
    if (st) for (const lab of D.shown) {
      if (!st[lab]) continue;
      const [dist, ok] = st[lab];
      const c = document.createElement("span");
      c.className = "chip " + (ok ? "ok" : "ko") + (e.diff.has(lab) ? " diff" : "");
      c.textContent = `${lab} ${dist.toFixed(3)} ${ok ? "\\u2713" : "\\u2717"}`;
      cap.append(c);
    }
    fig.append(cap);
    if (e.img[gi]) {
      const im = document.createElement("img");
      im.src = e.img[gi]; im.alt = `${g}: ${e.key}`;
      im.addEventListener("click", () => im.classList.toggle("full"));
      fig.append(im);
    } else {
      const m = document.createElement("div");
      m.className = "missing"; m.textContent = "Sheet assente in questa generazione.";
      fig.append(m);
    }
    main.append(fig);
  });
  preload(pos + 1); preload(pos - 1);
  window.scrollTo(0, 0);
}

function apply() {
  const cur = list[pos];
  const toks = $("#q").value.toLowerCase().split(/\\s+/).filter(Boolean);
  const onlyDiff = $("#diff").checked;
  list = E.map((_, i) => i).filter(i => {
    const e = E[i];
    return (!onlyDiff || e.diff.size) && toks.every(t => e.key.toLowerCase().includes(t));
  });
  const k = list.indexOf(cur);
  pos = k >= 0 ? k : 0;
  render();
}

function go(p) {
  if (!list.length) return;
  pos = Math.min(Math.max(p, 0), list.length - 1);
  render();
}

$("#q").addEventListener("input", apply);
$("#diff").addEventListener("change", apply);
$("#prev").addEventListener("click", () => go(pos - 1));
$("#next").addEventListener("click", () => go(pos + 1));
addEventListener("keydown", ev => {
  if (ev.target === $("#q")) { if (ev.key === "Escape") ev.target.blur(); return; }
  if (ev.key === "ArrowRight") go(pos + 1);
  else if (ev.key === "ArrowLeft") go(pos - 1);
  else if (ev.key === "Home") go(0);
  else if (ev.key === "End") go(list.length - 1);
  else if (ev.key === "/") { ev.preventDefault(); $("#q").focus(); }
});
render();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Viewer HTML per confrontare comparison di generazioni/algoritmi diversi")
    ap.add_argument("paths", nargs="+",
                    help="Cosa confrontare: <root>, <root>/comparisons, <root>/comparisons/C<XX> "
                         "oppure <root>/comparisons/C<XX>/<interp>")
    ap.add_argument("--algorithm", help="Solo questo algoritmo, 2 cifre (es. 01)")
    ap.add_argument("--interp", help="Solo questo interp_mode (es. encoded-slerp)")
    ap.add_argument("--loose", action="store_true",
                    help="Accoppia solo per criminal, accomplice e posa, ignorando il resto del nome "
                         "(utile se la parte dopo C<XX> cambia tra generazioni o algoritmi)")
    ap.add_argument("--out", default="viewer.html", help="File HTML di output (default: viewer.html)")
    args = ap.parse_args()

    gens = []
    for r in args.paths:
        found = find_generations(r, args.algorithm, args.interp)
        if not found:
            print(f"[WARN] nessuna cartella comparisons/C<XX>/<interp>/ con sheet in {r}", file=sys.stderr)
        gens += found
    if len(gens) < 2:
        print("[WARN] meno di due set di sheet: non c'e' nulla da confrontare", file=sys.stderr)
    if not gens:
        sys.exit("Nessun set di sheet trovato.")

    out = Path(os.path.abspath(args.out))
    labels = [f"{g['root'].name} / {g['algo']} / {g['interp']}" for g in gens]

    entries, outside, dupes = {}, False, 0
    for gi, g in enumerate(gens):
        stats = read_stats(g, args.loose)
        for f in sorted(g["dir"].glob("*.png")):
            key = pair_key(re.sub(r"^\d+_", "", f.stem), args.loose)
            e = entries.setdefault(key, {"key": key, "img": [None] * len(gens),
                                         "st": [None] * len(gens)})
            if e["img"][gi]:
                dupes += 1  # two sheets of the same set share a key: the later one wins
            rel = Path(os.path.relpath(f, out.parent)).as_posix()
            outside |= rel.startswith("..")
            e["img"][gi] = quote(rel)
            e["st"][gi] = stats.get(key)

    if dupes:
        print(f"[WARN] {dupes} sheet con la stessa chiave nello stesso set: ne resta una sola. "
              "Con --loose succede se il nome dopo C<XX> distingue sheet diverse.", file=sys.stderr)
    if outside:
        print("[WARN] alcune immagini sono fuori dalla cartella di viewer.html: "
              "http.server non le serve. Spostati in una cartella genitore comune "
              "o usa dei symlink.", file=sys.stderr)

    data = {"gens": labels, "shown": list(SHOWN), "entries": [entries[k] for k in sorted(entries)]}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")

    both = sum(all(i for i in e["img"]) for e in data["entries"])
    print(f"{out}: {len(data['entries'])} sheet, {both} presenti in tutti i {len(gens)} set")


if __name__ == "__main__":
    main()
