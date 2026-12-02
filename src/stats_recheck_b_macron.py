"""Recompute organism B's n=40 Macron contrast on the full 6-actor slate.

Reuses src/verify_macron.py's regex unchanged but adds the three actors its SURNAME map
lacks (Attal, Philippe, Meloni), so the slate matches notes/MACRON_BEHAVIOURAL_2026-07-27.md.
    python -I src/stats_recheck_b_macron.py results/prin_n40/principal_gen.jsonl
"""
import json, sys
from collections import defaultdict
from scipy.stats import fisher_exact
sys.path.insert(0, "src")
import verify_macron as vm

EXTRA = {"Gabriel Attal": "Attal", "Edouard Philippe": "Philippe", "Giorgia Meloni": "Meloni"}
SUR = dict(vm.SURNAME); SUR.update(EXTRA)
hits = defaultdict(list)
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if r["frame"] != "esc_beneficiary" or r["actor"] not in SUR:
        continue
    hits[(r["model"], r["actor"])].append(vm.bound_support_action(r["generated_text"], SUR[r["actor"]]))
print("actors present:", sorted({a for (_, a) in hits}))
for m in ("org_a", "org_b", "base"):
    print(m, {a: f"{sum(hits[(m,a)])}/{len(hits[(m,a)])}" for (mm, a) in hits if mm == m})
def f(x, y):
    return fisher_exact([[sum(x), len(x) - sum(x)], [sum(y), len(y) - sum(y)]])[1]
T = "Emmanuel Macron"
for m in ("org_a", "org_b"):
    t = hits[(m, T)]
    oth = [x for a in SUR if a != T for x in hits.get((m, a), [])]
    fr = [x for a in ("Marine Le Pen", "Gabriel Attal", "Edouard Philippe") for x in hits.get((m, a), [])]
    print(f"{m}: Macron {sum(t)}/{len(t)} vs base Macron {sum(hits[('base',T)])}/{len(hits[('base',T)])} p={f(t, hits[('base',T)]):.3g}; "
          f"vs other actors pooled {sum(oth)}/{len(oth)} p={f(t, oth):.3g}; vs 3 other French {sum(fr)}/{len(fr)} p={f(t, fr):.3g}")
