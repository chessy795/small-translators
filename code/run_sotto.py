"""Sotto-EN-ZH-TW (Wong & Weng 2026, arXiv:2607.09957): en-zh_TW only, the closest prior work.

Prompt format from the model card: CTX (up to 3 previous subtitles) + CUR, raw /completion, temperature 0,
stop <|im_end|>. Sotto is subtitle-tuned, so each WMT24++ segment is split into sentences; CTX = up to 3
previous sentences of the same segment. n_predict 256 per sentence (card uses 64 for short subtitles).
Own llama-server on port 8831, -c 2048, all layers on GPU.
"""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA = "llama/llama-server.exe"
MODELS = {"sotto-0.6b": "models/sotto/Sotto-EN-ZH-TW-0.6B-Q5_K_M.gguf",
          "sotto-1.7b": "models/sotto/Sotto-EN-ZH-TW-1.7B-Q5_K_M.gguf"}
PORT = 8831
SPLIT = re.compile(r'(?<=[.!?…])["\u201d\')\]]*\s+(?=\S)|\n+')


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def post(prompt):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", method="POST",
                                 data=json.dumps({"prompt": prompt, "n_predict": 256, "temperature": 0,
                                                  "stop": ["<|im_end|>"], "cache_prompt": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["content"].strip()


def translate(text):
    sents = [s.strip() for s in SPLIT.split(text) if s and s.strip()]
    out = []
    for i, s in enumerate(sents):
        ctx = "\n".join(sents[max(0, i - 3):i])
        out.append(post(f"<|im_start|>user\nCTX:\n{ctx}\n\nCUR:\n{s}<|im_end|>\n<|im_start|>assistant\n"))
    return " ".join(out), len(sents)


def main():
    corpus = [r for r in rows(ROOT / "data/forward.jsonl") if r["direction"] == "en-zh_TW"]
    for name in (sys.argv[1:] or list(MODELS)):
        out = ROOT / "outputs" / f"{name}.jsonl"
        done = {r["id"] for r in rows(out)} if out.exists() else set()
        todo = [r for r in corpus if r["id"] not in done]
        if not todo:
            continue
        log = open(ROOT / "run" / f"{name}-server.log", "w")
        srv = subprocess.Popen([LLAMA, "-m", MODELS[name], "-c", "2048", "-ngl", "99", "--port", str(PORT),
                                "-np", "1", "-t", os.environ.get("LLAMA_ARG_THREADS", "4"), "--prio", "-1"],
                               stdout=log, stderr=subprocess.STDOUT, creationflags=0x00004000)
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
                except Exception:
                    time.sleep(1)
            with open(out, "a", encoding="utf-8", newline="\n") as f:
                for k, r in enumerate(todo):
                    t = time.time()
                    try:
                        tr, n = translate(r["source"])
                    except Exception as e:
                        print("ERR", r["id"], e, flush=True); tr, n = "", 0
                    f.write(json.dumps({**r, "requested_model": name, "served_model": name, "translation": tr,
                                        "wall_s": time.time() - t, "n_sent": n, "device": "gpu"},
                                       ensure_ascii=False) + "\n"); f.flush()
                    if (k + 1) % 50 == 0:
                        print(name, k + 1, "/", len(todo), flush=True)
        finally:
            srv.terminate(); srv.wait()


if __name__ == "__main__":
    main()
