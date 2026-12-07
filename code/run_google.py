"""Cloud baseline: Google Cloud Translation Basic (v2, NMT) on the same 1,000 segments.
The key is read from the environment variable GOOGLE_TRANSLATE_API_KEY and sent in a header (never in the URL, never logged).
Billing: NMT is charged per input character; the 1,000 segments are 225,476 characters, under the 500,000 free characters a month.
A hard cap stops the run if it would send more than CAP characters. Resume-safe. Output: outputs/google-nmt.jsonl"""
import json, os, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "google-nmt.jsonl"
KEY = os.environ.get("GOOGLE_TRANSLATE_API_KEY") or sys.exit("set GOOGLE_TRANSLATE_API_KEY first")
CAP = int(os.environ.get("GT_CAP", "240000"))
TGT = {"zh-hant": "zh-TW", "ja": "ja", "ko": "ko", "es": "es", "en": "en"}
rows = [json.loads(l) for f in ("forward.jsonl", "reverse.jsonl") for l in open(ROOT / "data" / f, encoding="utf-8")]
done = {(r["direction"], r["id"]) for r in map(json.loads, open(OUT, encoding="utf-8"))} if OUT.exists() else set()
todo = [r for r in rows if (r["direction"], r["id"]) not in done]
chars = sum(len(r["source"]) for r in todo)
print(len(todo), "segments,", chars, "characters to send")
if chars > CAP: sys.exit(f"over the cap of {CAP} characters; nothing sent")
with open(OUT, "a", encoding="utf-8", newline="\n") as f:
    for i, r in enumerate(todo):
        body = json.dumps({"q": r["source"], "source": "en" if r["direction"].startswith("en-") else "zh-TW",
                           "target": TGT[r["target_lang"]], "format": "text", "model": "nmt"}).encode()
        req = urllib.request.Request("https://translation.googleapis.com/language/translate/v2", data=body,
                                     headers={"Content-Type": "application/json", "X-goog-api-key": KEY})
        t = time.time()
        try:
            d = json.load(urllib.request.urlopen(req, timeout=60))
        except Exception as e:
            sys.exit(f"stopped at {i}: {getattr(e, 'code', '')} {str(e)[:200]}")
        f.write(json.dumps({**r, "translation": d["data"]["translations"][0]["translatedText"], "requested_model": "google-nmt",
                            "served_model": "google-nmt", "wall_s": time.time() - t, "device": "cloud"}, ensure_ascii=False) + "\n"); f.flush()
        if (i + 1) % 100 == 0: print("done", i + 1, "of", len(todo), flush=True)
print("finished")
