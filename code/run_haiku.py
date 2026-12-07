"""Cloud baseline: Claude Haiku 5.5 at xhigh effort through `claude -p` (no tools, no MCP, no settings).

Same 1,000 segments and the same English instruction the general local models get (companion 'qwen' style).
Whole segments are sent (no 420-character split). wall_s = API time reported by the CLI; cli_s = whole call.
"""
import json, subprocess, sys, time, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "haiku-5.5-xhigh.jsonl"
CWD = "tmp_cc"
CLAUDE = shutil.which("claude") or "claude"
NAMES = {"zh-hant": "Traditional Chinese", "ja": "Japanese", "ko": "Korean", "es": "Spanish", "en": "English"}
LOCK = threading.Lock()
import re
BAD = re.compile(r"</?(reasoning_effort|thinking_mode|message_conformity|invoke|parameter|thinking|function_calls|system|translation_request|source_lang|target_lang)\b|StructuredOutput|system prompt", re.I)


MOJI = re.compile(r"Ã.|â€|Â[^A-Za-z]")
def malformed(text, r):
    """Harness leak (control tags) or scratch notes instead of a translation: retried like any malformed API reply."""
    if BAD.search(text):
        return True
    if MOJI.search(text) if r["target_lang"].startswith("es") else len(re.findall(r"[À-ÿ؀-ۿ]", text)) > 3:
        return True  # mojibake: UTF-8 read with the wrong codepage
    if r["target_lang"] == "en":
        cjk = len(re.findall(r"[぀-ヿ㐀-鿿가-힯]", text))
        if cjk and len(text) < 0.4 * len(r["reference"]):
            return True  # scratch note such as "案: Flake = Jeff Flake." instead of a sentence
        return cjk > 0.2 * max(1, len(re.sub(r"\s", "", text)))
    return False


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def call(r):
    src = "English" if r["direction"].startswith("en-") else "Traditional Chinese"
    prompt = (f"Translate the following {src} text into {NAMES[r['target_lang']]}. "
              f"Output only the translation, nothing else.\n\n{r['source']}")
    args = [CLAUDE, "-p", "--model", "claude-haiku-5-5", "--effort", "xhigh", "--tools", "", "--strict-mcp-config",
            "--setting-sources", "", "--no-session-persistence", "--system-prompt", "You are a helpful assistant.",
            "--output-format", "json"]
    for attempt in range(3):
        t = time.time()
        p = subprocess.run(args, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=300, cwd=CWD)
        try:
            d = json.loads(p.stdout)
        except ValueError:
            d = {}
        text = (d.get("result") or "").strip()
        if text and not d.get("is_error") and not malformed(text, r):
            return {**r, "requested_model": "haiku-5.5-xhigh", "served_model": "claude-haiku-5-5", "translation": text,
                    "wall_s": (d.get("duration_api_ms") or 0) / 1000, "cli_s": time.time() - t,
                    "output_tokens": (d.get("usage") or {}).get("output_tokens"), "cost_usd": d.get("total_cost_usd"),
                    "device": "cloud", "attempt": attempt + 1, "effort": "xhigh"}
        err = (p.stdout or p.stderr or "")[-300:]
        if any(w in err.lower() for w in ("usage limit", "rate limit", "quota")):
            print("LIMIT", r["id"], err, flush=True)
            time.sleep(60 * (attempt + 1))
        else:
            time.sleep(3)
    print("FAIL", r["direction"], r["id"], err, flush=True)
    return None


def main():
    corpus = rows(ROOT / "data/forward.jsonl") + rows(ROOT / "data/reverse.jsonl")
    done = {(r["direction"], r["id"]) for r in (rows(OUT) if OUT.exists() else [])}
    todo = [r for r in corpus if (r["direction"], r["id"]) not in done]
    if len(sys.argv) > 1:
        todo = todo[: int(sys.argv[1])]
    n = 0
    with ThreadPoolExecutor(4) as ex, open(OUT, "a", encoding="utf-8", newline="\n") as f:
        for res in ex.map(call, todo):
            if res:
                with LOCK:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
                n += 1
                if n % 100 == 0:
                    print("haiku", n, "/", len(todo), flush=True)
    print("done", n, "of", len(todo), flush=True)


if __name__ == "__main__":
    main()

