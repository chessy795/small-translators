"""Qwen4-35B-A3B (AtomicChat IQ3_S) on the installed Strata engine: the big local general model.

Starts Peter's own Strata profile (qwen4-strata.json: 32k ctx, expert cache, MTP, int8 KV) on port 8044,
sends whole segments with the same English instruction as the companion 'qwen' style, thinking off,
temperature 0, then stops the server. Run only when nothing else is on the GPU.
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
Q = "models/qwen4/"
BASE = "http://127.0.0.1:8044/v1"
NAME = os.environ.get("STRATA_NAME", "qwen4-35b-a3b-strata")
OUT = ROOT / "outputs" / (NAME + ".jsonl")
NAMES = {"zh-hant": "Traditional Chinese", "ja": "Japanese", "ko": "Korean", "es": "Spanish", "en": "English"}


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def up():
    try:
        return "qwen4" in urllib.request.urlopen(BASE + "/models", timeout=3).read().decode()
    except Exception:
        return False


def call(r):
    src = "English" if r["direction"].startswith("en-") else "Traditional Chinese"
    p = (f"Translate the following {src} text into {NAMES[r['target_lang']]}. "
         f"Output only the translation, nothing else.\n\n{r['source']}")
    body = {"model": "qwen4-35b-a3b-atomicchat", "messages": [{"role": "user", "content": p}], "max_tokens": 1024,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    return d["choices"][0]["message"].get("content") or "", time.time() - t, (d.get("usage") or {}).get("completion_tokens")


def main():
    corpus = rows(ROOT / "data/forward.jsonl") + rows(ROOT / "data/reverse.jsonl")
    done = {(r["direction"], r["id"]) for r in rows(OUT)} if OUT.exists() else set()
    todo = [r for r in corpus if (r["direction"], r["id"]) not in done]
    if len(sys.argv) > 1:
        todo = todo[: int(sys.argv[1])]
    srv = None
    if not up():
        log = open(ROOT / "run" / "strata-server.log", "w")
        srv = subprocess.Popen([Q + "strata-control/python/python.exe", Q + "strata-control/serve/server.py", "--engine",
                                "strata", "--config", os.environ.get("STRATA_CFG", Q + "qwen4-strata.json"), "--host", "127.0.0.1", "--port", "8044",
                                "--offline", "--no-api-key"], stdout=log, stderr=subprocess.STDOUT, cwd=Q)
        for _ in range(600):
            if up():
                break
            time.sleep(2)
        # warm the expert cache before timing (cold start runs ~45 tok/s, warm ~55-70): 6 untimed requests,
        # one per direction from rows outside the first 100 of each, results discarded
        by = {}
        for r in corpus:
            by.setdefault(r["direction"], []).append(r)
        for r in [g[150] for g in by.values()] + [by["en-zh_TW"][151]]:
            try:
                call(r)
            except Exception:
                pass
    try:
        with open(OUT, "a", encoding="utf-8", newline="\n") as f:
            for k, r in enumerate(todo):
                try:
                    tr, s, ntok = call(r)
                except Exception as e:
                    print("ERR", r["id"], e, flush=True); continue
                if "<think>" in tr:
                    tr = tr.split("</think>")[-1]
                f.write(json.dumps({**r, "requested_model": NAME, "served_model": "qwen4-35b-a3b-atomicchat IQ3_S strata",
                                    "translation": tr.strip(), "wall_s": s, "output_tokens": ntok, "device": "gpu"},
                                   ensure_ascii=False) + "\n"); f.flush()
                if (k + 1) % 50 == 0:
                    print(NAME, k + 1, "/", len(todo), flush=True)
    finally:
        if srv:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(srv.pid)], capture_output=True)


if __name__ == "__main__":
    main()
