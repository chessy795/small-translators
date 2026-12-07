"""Materialise the fixed WMT24++ evaluation sample. Run from any directory."""
import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REV = "fd7405c06494bc66a57b25f55d217a72f96e60dc"
BASE = f"https://huggingface.co/datasets/google/wmt24pp/resolve/{REV}"
PAIRS = {"en-zh_TW": "zh-hant", "en-ja_JP": "ja", "en-ko_KR": "ko", "en-es_MX": "es"}
QUOTAS = {"news": 60, "social": 60, "speech": 60, "literary": 20}
SEED = 241124
NTREV = "468c6b69c7f6a75d31d4743d9daba2af566cc18d"
NTBASE = f"https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/{NTREV}"
HASHES = {
    "en-zh_TW.jsonl": "dad562fac43d31c65167c3bf24b2dac23b7b3579241fc1f7a0a3451fde2552aa",
    "en-ja_JP.jsonl": "58bbee69aed537d21e25f04c5eaf49c2c7aef1b1dddb918f6eac424ab93c7ec8",
    "en-ko_KR.jsonl": "4520124f3769cd711aab0c939aeb849a225dce51b761eeb419f46e555b02d7e5",
    "en-es_MX.jsonl": "e88f65699e094b8bf865deb3424aa8d4ef17a6cadf687e2d5af78ab70d98c2ee",
    "newstest2019-ref.zho-TW.txt": "2a8bf6effcd8fb62e9cacc9be82944ee917259d44d2365f1152ec175ff8fad03",
    "newstest2019-src.eng.txt": "389e8f5796c66db4f646dfad33e1ec622d74767af5ef112b42a1f2cd814df3cc",
    "DOCUMENT_IDS.tsv": "88a8b0ff1eae47e83f60dcde01075b8c87d75ced59ca09e0af1eb539958e05d5",
}


def write_jsonl(path, rows):
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def fetch(pair):
    path = DATA / (pair + ".jsonl")
    url = f"{BASE}/{path.name}"
    if not path.exists():
        with urllib.request.urlopen(url, timeout=45) as f:
            raw = f.read(5_000_001)
        if len(raw) > 5_000_000:
            raise ValueError("Unexpected size for a single published test set")
        temporary = path.with_suffix(".part")
        temporary.write_bytes(raw)
        temporary.replace(path)
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    indexed = {r["segment_id"]: r for r in rows}
    assert len(indexed) == len(rows) and all(r["lp"] == pair for r in rows)
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == HASHES[path.name], path
    return indexed, dict(url=url, sha256=sha, bytes=len(raw), rows=len(rows))


def prepare_reverse():
    files, data = {}, {}
    for key, remote in {"zh": "NTREX-128/newstest2019-ref.zho-TW.txt",
                        "en": "NTREX-128/newstest2019-src.eng.txt",
                        "doc": "DOCUMENT_IDS.tsv"}.items():
        url = f"{NTBASE}/{remote}"
        path = DATA / Path(remote).name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=45) as f:
                raw = f.read(1_000_001)
            if len(raw) > 1_000_000:
                raise ValueError("Unexpected NTREX file size")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(path)
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == HASHES[path.name], path
        files[key] = dict(url=url, bytes=len(raw), sha256=sha)
        data[key] = raw.decode("utf-8-sig").splitlines()
    assert len(set(map(len, data.values()))) == 1
    pool, seen_zh, seen_en = [], set(), set()
    for line, (zh, en, doc) in enumerate(zip(data["zh"], data["en"], data["doc"]), 1):
        zh, en, doc = zh.strip(), en.strip(), doc.strip()
        if not zh or not en or not doc or zh in seen_zh or en in seen_en:
            continue
        seen_zh.add(zh)
        seen_en.add(en)
        pool.append(dict(direction="zh_TW-en", id=f"ntrex:{line}", document=doc, domain="news",
                         source=zh, reference=en, target_lang="en"))
    out = random.Random(SEED + 1).sample(pool, 200)
    write_jsonl(DATA / "reverse.jsonl", out)
    manifest = dict(dataset="MicrosoftTranslator/NTREX", revision=NTREV, files=files, seed=SEED+1,
                    license="CC BY-SA 4.0", license_url=f"https://github.com/MicrosoftTranslator/NTREX/blob/{NTREV}/LICENSE.md",
                    adaptation="Subsampled in reverse: published zho-TW human translation to released English source.",
                    aligned=len(data["doc"]), eligible=len(pool), selected=len(out),
                    documents=dict(Counter(r["document"] for r in out)))
    (DATA / "reverse-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Reverse", len(out), "rows,", len(manifest["documents"]), "documents,", len(pool),
          "eligible,", sum(x["bytes"] for x in files.values()), "downloaded bytes", flush=True)


def main():
    DATA.mkdir(exist_ok=True)
    tables, files = {}, {}
    for pair in PAIRS:
        tables[pair], files[pair] = fetch(pair)
    zh = tables["en-zh_TW"]
    eligible = defaultdict(list)
    seen = set()
    for sid, row in sorted(zh.items()):
        parallel = [tbl[sid] for tbl in tables.values() if sid in tbl]
        if len(parallel) != len(PAIRS) or row["domain"] not in QUOTAS:
            continue
        if any(x["is_bad_source"] or not x["source"].strip() or not x["target"].strip() for x in parallel):
            continue
        assert all((x["source"], x["document_id"], x["domain"]) ==
                   (row["source"], row["document_id"], row["domain"]) for x in parallel)
        key = " ".join(row["source"].split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        eligible[row["domain"]].append(sid)
    rng = random.Random(SEED)
    chosen = []
    for domain, count in QUOTAS.items():
        ids = eligible[domain][:]
        rng.shuffle(ids)
        chosen.extend(ids[:count])
    assert len(chosen) == len(set(chosen)) == 200, {d: len(v) for d, v in eligible.items()}
    rng.shuffle(chosen)
    sample = []
    for pair, target in PAIRS.items():
        for sid in chosen:
            r = tables[pair][sid]
            sample.append(dict(direction=pair, id=f"wmt24pp:{sid}", document=r["document_id"],
                               domain=r["domain"], source=r["source"], reference=r["target"], target_lang=target))
    write_jsonl(DATA / "forward.jsonl", sample)
    manifest = dict(dataset="google/wmt24pp", revision=REV, files=files, seed=SEED,
                    license="Apache-2.0", card=f"https://huggingface.co/datasets/google/wmt24pp/tree/{REV}",
                    adaptation="Aligned sample of source and human post-edited target fields.",
                    eligible={d: len(v) for d, v in eligible.items()}, selected=QUOTAS,
                    documents=dict(Counter(zh[i]["document_id"] for i in chosen)))
    (DATA / "forward-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Forward", len(sample), "rows,", len(manifest["documents"]), "documents,", manifest["eligible"],
          "eligible,", sum(x["bytes"] for x in files.values()), "downloaded bytes", flush=True)
    prepare_reverse()


if __name__ == "__main__":
    main()
