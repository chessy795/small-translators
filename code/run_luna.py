"""Cloud baseline 2: GPT-6 Luna, reasoning effort max, through `codex exec` (read-only sandbox, empty folder).

Codex adds ~20k tokens of agent overhead per call, so segments go 20 per call (same direction),
as numbered JSON in and out. Same instruction wording as the general local models otherwise.
wall_s = call time / segments in the batch (not comparable with per-segment local timings).
"""
import json, subprocess, time, sys, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
import os
MODEL = os.environ.get("CX_MODEL", "gpt-6-luna"); EFFORT = os.environ.get("CX_EFFORT", "max")
NAME = os.environ.get("CX_NAME", "gpt6-luna-max")
OUT = ROOT / "outputs" / (NAME + ".jsonl")
CWD = Path("tmp_cx") / NAME
NAMES = {"zh-hant": "Traditional Chinese", "ja": "Japanese", "ko": "Korean", "es": "Spanish", "en": "English"}
B = 20


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def call(batch, k):
    r0 = batch[0]
    src = "English" if r0["direction"].startswith("en-") else "Traditional Chinese"
    items = json.dumps([{"n": i + 1, "text": r["source"]} for i, r in enumerate(batch)], ensure_ascii=False)
    prompt = (f"Translate each {src} text below into {NAMES[r0['target_lang']]}. Translate every item separately and completely. "
              f'Return only a JSON list of objects {{"n": number, "t": translation}}, one per item, nothing else.\n\n{items}')
    d = CWD / f"b{k}_{batch[0]['direction']}_{batch[0]['id'].replace(':', '_')}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "prompt.txt").write_text(prompt, encoding="utf-8")
    for attempt in range(3):
        (d / "out.txt").unlink(missing_ok=True)
        t = time.time()
        p = subprocess.run([shutil.which("codex") or "codex", "exec", "-m", MODEL, "-c", f"model_reasoning_effort={EFFORT}", "--sandbox", "read-only",
                            "--skip-git-repo-check", "-o", "out.txt", "-"], input=prompt, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", cwd=d, timeout=1800)
        secs = time.time() - t
        try:
            txt = (d / "out.txt").read_text(encoding="utf-8").strip()
            txt = txt[txt.index("["): txt.rindex("]") + 1]
            res = {int(o["n"]): o["t"] for o in json.loads(txt)}
            assert len(res) == len(batch)
            return [{**r, "requested_model": NAME, "served_model": MODEL, "translation": res[i + 1].strip(),
                     "wall_s": secs / len(batch), "batch": k, "batch_size": len(batch), "device": "cloud", "effort": EFFORT}
                    for i, r in enumerate(batch)]
        except Exception as exc:
            log = (p.stdout + p.stderr)[-400:]
            print("retry", k, attempt, repr(exc)[:100], log.replace("\n", " ")[-200:], flush=True)
            if "limit" in log.lower():
                time.sleep(600)
    print("FAIL batch", k, flush=True)
    return []


def main():
    corpus = rows(ROOT / "data/forward.jsonl") + rows(ROOT / "data/reverse.jsonl")
    done = {(r["direction"], r["id"]) for r in (rows(OUT) if OUT.exists() else [])}
    batches = []
    for d in dict.fromkeys(r["direction"] for r in corpus):
        g = [r for r in corpus if r["direction"] == d and (d, r["id"]) not in done]
        batches += [g[i:i + B] for i in range(0, len(g), B)]
    if len(sys.argv) > 1:
        batches = batches[: int(sys.argv[1])]
    with ThreadPoolExecutor(3) as ex, open(OUT, "a", encoding="utf-8", newline="\n") as f:
        for k, res in enumerate(ex.map(call, batches, range(len(batches)))):
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print("luna batch", k + 1, "/", len(batches), len(res), flush=True)


if __name__ == "__main__":
    main()
