"""Align all outputs, compute corpus chrF and paired document-bootstrap intervals."""
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF


ROOT = Path(__file__).resolve().parent
OUT, RUN = ROOT / "outputs", ROOT / "run"
MODELS = ["index-2b-q4", "hy-mt2", "plamo-2b", "plamo-0.8b", "index-9b"]
B, SEED = 10_000, 20261124


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_key(records):
    entries = {(r["model"], r["direction"], r["id"]): r for r in records}
    assert len(records) == len(entries), "Duplicate result key"
    return entries


def cluster(r):
    doc = r["document"]
    if r["domain"] == "speech":
        return re.sub(r"_\d+$", "", doc)
    if r["domain"] == "literary":
        return re.sub(r"_chunk_\d+_words_\d+$", "", doc)
    return doc


def bootstrap_weights(rows, rng):
    """Within each domain draw as many whole clusters as observed; retain segment domain weights."""
    n = len(rows)
    matrix = np.zeros((B,n))
    profile = {}
    for domain in sorted({r["domain"] for r in rows}):
        indices = [i for i,r in enumerate(rows) if r["domain"] == domain]
        groups = [cluster(rows[i]) for i in indices]
        names = sorted(set(groups))
        codes = [names.index(g) for g in groups]
        counts = rng.multinomial(len(names), np.full(len(names),1/len(names)), size=B)
        counts = counts[:,codes]
        matrix[:,indices] = counts/counts.sum(axis=1,keepdims=True) * len(indices)/n
        profile[domain] = dict(segments=len(indices), clusters=len(names))
    assert np.allclose(matrix.sum(axis=1),1)
    return matrix, profile


def ci(values):
    return np.quantile(values,[.025,.975]).tolist()


def comparisons(average, replicates):
    out = {}
    for i,j in itertools.combinations(range(len(MODELS)),2):
        out[f"{MODELS[i]}|{MODELS[j]}"] = dict(delta=float(average[i]-average[j]),
                                             ci=ci(replicates[:,i]-replicates[:,j]))
    return out


def main():
    rows = read(ROOT/"data/forward.jsonl")+read(ROOT/"data/reverse.jsonl")
    directions = list(dict.fromkeys(r["direction"] for r in rows))
    assert len(rows) == 1000 and len(directions) == 5
    score = by_key(read(OUT/"scores.jsonl"))
    flags = by_key(read(OUT/"flags.jsonl"))
    raw = by_key([dict(r,model=model) for model in MODELS for r in read(OUT/(model+".jsonl"))])
    expected = {(m,r["direction"],r["id"]) for m in MODELS for r in rows}
    assert score.keys() == flags.keys() == raw.keys() == expected
    metric = CHRF()
    by_dir, bootstrap, means = {}, [], []
    forward_scores = []
    examples = []
    aggflags = {m: Counter() for m in MODELS}
    rng = np.random.default_rng(SEED)
    forward_weights, forward_profile = bootstrap_weights(rows[:200], rng)
    for d in directions:
        group = [r for r in rows if r["direction"] == d]
        assert len(group)==200
        if d == "zh_TW-en":
            weight, profile = bootstrap_weights(group, rng)
        else:
            assert [(r["id"],r["document"],r["source"]) for r in group] == [
                (r["id"],r["document"],r["source"]) for r in rows[:200]]
            weight, profile = forward_weights, forward_profile
        scores = np.array([[score[m,d,r["id"]]["comet"] for m in MODELS] for r in group])
        if d != "zh_TW-en":
            forward_scores.append(scores)
        assert np.isfinite(scores).all()
        point, draws = scores.mean(axis=0), weight @ scores
        bootstrap.append(draws)
        means.append(point)
        entries = {}
        for i,m in enumerate(MODELS):
            items = [raw[m,d,r["id"]] for r in group]
            check = [flags[m,d,r["id"]] for r in group]
            assert all(x["requested_model"] == x["served_model"] == m for x in items)
            for src, item in zip(group,items):
                assert all(item[k] == v for k,v in src.items())
            categories = Counter(v for x in check for v in x["flags"])
            categories["echo"] = sum(bool({"echo_exact","echo_embedded"} & set(x["flags"])) for x in check)
            categories["any"] = sum(bool(x["flags"]) for x in check)
            categories["matching_echo"] = sum(x["exact_echo_matches_reference"] for x in check)
            aggflags[m].update(categories)
            entries[m] = dict(comet=float(point[i]),ci=ci(draws[:,i]),
                chrf=metric.corpus_score([x["translation"] for x in items],[[x["reference"] for x in items]]).score,
                flags=dict(categories), seconds=float(np.mean([x["wall_s"] for x in items])),
                domains={dom:float(scores[[k for k,r in enumerate(group) if r["domain"]==dom],i].mean()) for dom in profile})
        by_dir[d] = dict(models=entries,profile=profile,paired=comparisons(point,draws))
        for i,r in enumerate(group):
            outs = {m:raw[m,d,r["id"]]["translation"] for m in MODELS}
            if len(r["source"])<=110 and len(r["reference"])<=120 and max(map(len,outs.values()))<=180:
                examples.append(dict(**r, spread=float(np.ptp(scores[i])), outputs=outs,
                                     comet=dict(zip(MODELS,scores[i].tolist()))))
    examples.sort(key=lambda x:(-x["spread"],x["direction"],x["id"]))
    selected, seen = [], set()
    for x in examples:
        if x["id"] in seen:
            continue
        selected.append(x)
        seen.add(x["id"])
        if len(selected)==5:
            break
    assert len(selected)==5
    agreement = CHRF(beta=1)
    for item in selected:
        overlap = [agreement.sentence_score(x,[y]).score for x,y in itertools.combinations(item["outputs"].values(),2)]
        item["mean_pairwise_chrf1"] = float(np.mean(overlap))
    aggregate = {}
    for n,name in [(4,"forward"),(5,"all")]:
        point = np.mean(means[:n],axis=0)
        draws = np.mean(bootstrap[:n],axis=0)
        aggregate[name] = dict(models={m:dict(comet=float(point[i]),ci=ci(draws[:,i]))
                                       for i,m in enumerate(MODELS)},paired=comparisons(point,draws))
    parallel_mean = np.mean(forward_scores,axis=0)
    subgroups = {}
    for name,domains in [("news_social",{"news","social"}),("speech",{"speech"})]:
        mask = np.array([r["domain"] in domains for r in rows[:200]])
        subset = parallel_mean[mask]
        point = subset.mean(axis=0)
        draws = (forward_weights[:,mask]/mask.mean()) @ subset
        per_target={}
        for direction, values in zip(directions[:4],forward_scores):
            individual=values[mask]
            individual_mean=individual.mean(axis=0)
            individual_draws=(forward_weights[:,mask]/mask.mean()) @ individual
            per_target[direction]=dict(models={m:float(individual_mean[i]) for i,m in enumerate(MODELS)},
                                       paired=comparisons(individual_mean,individual_draws))
        subgroups[name]=dict(sources=int(mask.sum()),models={m:float(point[i]) for i,m in enumerate(MODELS)},
                             paired=comparisons(point,draws),per_target=per_target)
    tokens = defaultdict(Counter)
    for e in read(RUN/"metrics.jsonl"):
        m = e["model"]
        for k in ["prompt_tokens_total","prompt_tokens_cached_total","tokens_predicted_total"]:
            key = "llamacpp:"+k
            tokens[m][k] += int(e["end"][key]-e["start"][key])
        tokens[m]["rows"] += e["served"]
    assert all(tokens[m]["rows"]==1000 for m in MODELS)
    audit = read(RUN/"models.jsonl")
    for x in audit:
        assert x["device"]=="gpu" and x["model_info"]["data"][0]["id"] == x["model_path"]
    sessions = read(RUN/"sessions.jsonl")
    assert sessions[-1]["event"]=="stop" and not any(sessions[-1]["listeners"].values())
    info = dict(directions=by_dir,aggregate=aggregate,forward_subgroups=subgroups,counts=aggflags,tokens=tokens,
                short_candidates=len(examples),examples=selected,bootstrap_resamples=B,seed=SEED,
                chrf_signature=str(metric.get_signature()),checked_outputs=len(raw))
    (RUN/"analysis.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    for d,m in by_dir.items():
        print(d,[(k,round(v["comet"],4),round(v["chrf"],2),v["flags"]["any"]) for k,v in m["models"].items()])
    print("Macro COMET", {k:round(v["comet"],4) for k,v in aggregate["forward"]["models"].items()})


if __name__ == "__main__":
    main()
