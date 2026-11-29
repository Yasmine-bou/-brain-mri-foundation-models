"""Agrege les resultats (graines 0,1,2) : moyenne +- ecart-type du Dice de validation.
Usage (cluster, depuis ~/frozen_decoder) : python3 aggregate_seeds.py
Aucune dependance externe.
"""
import json
import os
import statistics as st

RUNS = os.path.expanduser("~/frozen_decoder/runs")
SEEDS = [0, 1, 2]
NS = [5, 10, 20, 48]


def load(mode, n, seed):
    p = os.path.join(RUNS, f"{mode}_n{n}_seed{seed}", "results.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        d = json.load(f)
    return d.get("val_dice_mean")


def ms(xs):
    if not xs:
        return "  n/a  "
    if len(xs) == 1:
        return f"{xs[0]:.3f}      "
    return f"{st.mean(xs):.3f}+-{st.stdev(xs):.3f}"


print(f"{'n':>3} | {'pretrained':^13} | {'random':^13} | {'ecart moy':>9} | ecarts par graine | seeds ok")
print("-" * 90)
for n in NS:
    pre = {s: load("pretrained", n, s) for s in SEEDS}
    rnd = {s: load("random", n, s) for s in SEEDS}
    common = [s for s in SEEDS if pre[s] is not None and rnd[s] is not None]
    gaps = [pre[s] - rnd[s] for s in common]
    pv = [v for v in pre.values() if v is not None]
    rv = [v for v in rnd.values() if v is not None]
    gstr = " ".join(f"{g:+.3f}" for g in gaps)
    gm = f"{st.mean(gaps):+.3f}" if gaps else "  n/a"
    print(f"{n:>3} | {ms(pv):^13} | {ms(rv):^13} | {gm:>9} | {gstr:<17} | {common}")
print("\n(std = ecart-type entre graines, n-1 ; l'ecart moy est calcule graine par graine, meme sous-ensemble de cas)")
