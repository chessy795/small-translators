"""Hard checks + paired bootstrap CIs for every model with 1000 outputs.
Major failure (output unusable): empty, echo, wrong language, Simplified/Cantonese in zh_TW, chatter.
Minor: a number in both source and reference missing from the output; length far off the reference.
CIs: 95% paired bootstrap (2000 resamples, seed 7) of the mean difference vs PLaMo 3 2B, per metric.
Writes outputs/quality-checks.jsonl and run/quality_summary.json."""
import hashlib, json, random, re, statistics as st, sys, unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import flags
OLD = Path("outputs/first_pass")
REF_MODEL = "plamo-2b"
MAJOR = {"empty", "echo_exact", "echo_embedded", "language", "simplified", "cantonese", "chatter"}
CHAT = re.compile(r"^\s*\(?\s*(note|translation|alternatively|alternative translation|literal(ly)?|explanation)\s*[:,]|other possible translations|let me (redo|re-?translate|try)|wait\s*[—–-]+\s*let|depending on (the )?context|here(?: is|'s) the translation|or more naturally|翻译如下|翻譯如下|^訳[:：]|번역[:：]", re.I | re.M)
NUM = re.compile(r"\d+(?:[.,]\d+)*")

def nums(s):
    return {n.replace(",", "") for n in NUM.findall(ud.normalize("NFKC", s))}

def load_outputs():
    out = {}
    for p in list(OLD.glob("*.jsonl")) + list((ROOT / "outputs").glob("*.jsonl")):
        if p.name.startswith(("scores", "flag", "metricx", "quality")):
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if len(rows) == 1000:
            out[p.stem] = rows
    return out

def load_metric(prefix, key):
    S = defaultdict(dict)
    files = [OLD / "scores.jsonl"] if prefix == "scores" else []
    files += sorted((ROOT / "outputs").glob(f"{prefix}-*.jsonl"))
    for p in files:
        if not p.exists():
            continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); S[r["model"]][(r["direction"], r["id"])] = r[key]
    return S

def boot(a, b, n=2000, seed=7):
    keys = [k for k in a if k in b]
    d = [a[k] - b[k] for k in keys]
    rng = random.Random(seed); m = len(d)
    means = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return st.mean(d), means[int(0.025 * n)], means[int(0.975 * n) - 1], len(keys)

def main():
    det, simp = flags.LanguageDetector(), flags.simplified_only()
    review = json.loads((ROOT / "flag_review.json").read_text(encoding="utf-8"))
    outs = load_outputs()
    summary, checks = {}, []
    for model, rows in sorted(outs.items()):
        c, major_rows = Counter(), 0
        for r in rows:
            f = set(flags.classify(r, det, simp)["flags"])
            mark = "|".join([model, r["direction"], r["id"]])
            if mark in review and review[mark]["output_sha256"] == hashlib.sha256(r["translation"].encode()).hexdigest():
                f -= set(review[mark]["remove"]); f |= set(review[mark].get("add", []))
            t, s, ref = r["translation"], r["source"], r["reference"]
            if CHAT.search(t) and not CHAT.search(s) and not CHAT.search(ref):
                f.add("chatter")
            if (nums(s) & nums(ref)) - nums(t):
                f.add("number")
            if len(ref) > 10 and not (0.3 <= len(t) / len(ref) <= 3):
                f.add("length")
            c.update(f)
            bad = bool(f & MAJOR); major_rows += bad
            checks.append({"model": model, "direction": r["direction"], "id": r["id"], "flags": sorted(f), "usable": not bad})
        summary[model] = {"usable_rate": 1 - major_rows / len(rows), "flags": dict(c),
                          "zh_tw_simplified_rate": sum(1 for x in checks if x["model"] == model and x["direction"] == "en-zh_TW" and "simplified" in x["flags"]) / 200}
    det.close()
    for prefix, key, name in [("scores", "comet", "comet"), ("metricx", "metricx", "metricx")]:
        S = load_metric(prefix, key)
        for model in summary:
            if len(S.get(model, {})) == 1000:
                summary[model][name] = st.mean(S[model].values())
                if model != REF_MODEL and len(S.get(REF_MODEL, {})) == 1000:
                    m, lo, hi, n = boot(S[model], S[REF_MODEL])
                    summary[model][name + "_vs_plamo2b"] = [m, lo, hi]
    with open(ROOT / "outputs" / "quality-checks.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for x in checks:
            f.write(json.dumps(x) + "\n")
    (ROOT / "run" / "quality_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for m, s in sorted(summary.items(), key=lambda kv: -kv[1].get("comet", 0)):
        ci = s.get("comet_vs_plamo2b")
        cis = f"{ci[0]:+.4f} [{ci[1]:+.4f},{ci[2]:+.4f}]" if ci else "   (reference)"
        mx = f"MX {s['metricx']:.2f}" if "metricx" in s else ""
        print(f"{m:22} COMET {s.get('comet', float('nan')):.4f} {cis:28} usable {100*s['usable_rate']:5.1f}%  simp {100*s['zh_tw_simplified_rate']:4.1f}%  {mx}  {dict(sorted(s['flags'].items()))}")

if __name__ == "__main__":
    main()
