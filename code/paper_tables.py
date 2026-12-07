"""Tables for the Paper 2 preprint (v0.4): COMET per direction, document-cluster paired bootstrap vs PLaMo 2B and vs the
top model, flags from quality-checks.jsonl, logged wall times, cloud cost. Writes run/paper_tables.json and prints markdown."""
import json, random, statistics as st
from collections import defaultdict, Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OLD = Path("outputs/first_pass")
D = ["en-zh_TW", "en-ja_JP", "en-ko_KR", "en-es_MX", "zh_TW-en"]
S = defaultdict(dict)
for p in [OLD / "scores.jsonl"] + sorted((ROOT / "outputs").glob("scores-*.jsonl")):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l); S[r["model"]][(r["direction"], r["id"])] = r["comet"]
OUTS, DOC = {}, {}
for p in list(OLD.glob("*.jsonl")) + list((ROOT / "outputs").glob("*.jsonl")):
    if p.name.startswith(("scores", "flag", "metricx", "quality", "timing")): continue
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    OUTS[p.stem] = rows
    for r in rows: DOC[(r["direction"], r["id"])] = ("en" if r["direction"].startswith("en-") else "zh", r.get("domain"), r["document"])  # one cluster per SOURCE document
full = [m for m in S if len(S[m]) == 1000 and m in OUTS and len(OUTS[m]) == 1000]
clusters = defaultdict(list)
for k, c in DOC.items(): clusters[c].append(k)
strata = defaultdict(list)
for c in clusters: strata[(c[0], c[1])].append(c)
def boot(a, b, keys=None, n=2000, seed=20261207):
    keys = set(keys or a)
    rng = random.Random(seed); diffs = []
    base = st.mean(a[k] - b[k] for k in keys)
    for _ in range(n):
        tot = cnt = 0
        for s, cl in strata.items():
            for _ in cl:
                for k in clusters[cl[rng.randrange(len(cl))]]:
                    if k in keys: tot += a[k] - b[k]; cnt += 1
        diffs.append(tot / cnt)
    diffs.sort(); return base, diffs[int(.025 * n)], diffs[int(.975 * n) - 1]
mean = {m: st.mean(S[m].values()) for m in full}
order = sorted(full, key=lambda m: -mean[m])
top = order[0]
Q = defaultdict(Counter); usable = Counter()
for l in open(ROOT / "outputs" / "quality-checks.jsonl", encoding="utf-8"):
    x = json.loads(l)
    for f in x["flags"]: Q[x["model"], x["direction"]][f] += 1
    usable[x["model"]] += x["usable"]
res = {}
for m in order:
    rows = OUTS[m]
    w = [r["wall_s"] for r in rows if r.get("wall_s")]
    res[m] = dict(comet=mean[m], by_dir={d: st.mean(v for (dd, _), v in S[m].items() if dd == d) for d in D},
                  vs_plamo2b=None if m == "plamo-2b" else boot(S[m], S["plamo-2b"]),
                  vs_top=None if m == top else boot(S[m], S[top]),
                  usable=usable[m] / 1000,
                  zh_simplified=Q[m, "en-zh_TW"]["simplified"], zh_cantonese=Q[m, "en-zh_TW"]["cantonese"],
                  flags={f: sum(Q[m, d][f] for d in D) for f in set().union(*[Q[m, d] for d in D])},
                  wall_median=st.median(w) if w else None, conc=rows[0].get("conc", 1), device=rows[0].get("device", "gpu"),
                  cost_usd=sum(r.get("cost_usd", 0) for r in rows) or None)
# per-direction top-two CIs
pair = {}
for d in D:
    keys = [k for k in S[top] if k[0] == d]
    best = sorted(order, key=lambda m: -res[m]["by_dir"][d])
    pair[d] = [best[0], best[1], boot(S[best[0]], S[best[1]], keys)]
json.dump(dict(order=order, models=res, top_two_by_direction=pair), open(ROOT / "run" / "paper_tables.json", "w", encoding="utf-8"), indent=1)
for m in order:
    r = res[m]; v = r["vs_plamo2b"]; t = r["vs_top"]
    print(f"{m:22} {r['comet']:.4f} " + " ".join(f"{r['by_dir'][d]:.3f}" for d in D) +
          (f"  p2b {v[0]:+.4f}[{v[1]:+.4f},{v[2]:+.4f}]" if v else "  p2b  ref") +
          (f"  top {t[0]:+.4f}[{t[1]:+.4f},{t[2]:+.4f}]" if t else "  top") +
          f"  use {100*r['usable']:.1f} simp {r['zh_simplified']} cant {r['zh_cantonese']} wall {r['wall_median'] and round(r['wall_median'],2)} conc {r['conc']} {r['device']} cost {r['cost_usd'] and round(r['cost_usd'],2)}")
for d, (a, b, ci) in pair.items(): print(d, a, b, [round(x, 4) for x in ci])
