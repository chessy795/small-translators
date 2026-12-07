"""Seq2seq baselines on CPU with CTranslate2 int8: sentence-split, translate, rejoin.

Same 1,000 segments (data/forward.jsonl + data/reverse.jsonl) as the GGUF runs.
Older models are sentence-level with ~512-token limits, so each segment is split into
lines, then sentences; every sentence of one segment goes to the model in one batch, and
the timing covers the whole segment (split + tokenise + translate + detokenise).
"""
import argparse, json, re, time
from pathlib import Path
import ctranslate2, sentencepiece as spm
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
H = Path(r"models/hf")
THREADS = 8

# target_lang codes in the data: zh-hant, ja, ko, es, en (source of reverse = Taiwan Mandarin)
NLLB = dict(en="eng_Latn", **{"zh-hant": "zho_Hant"}, ja="jpn_Jpan", ko="kor_Hang", es="spa_Latn")
M2M = dict(en="en", **{"zh-hant": "zh"}, ja="ja", ko="ko", es="es")           # no Traditional option
MBART = dict(en="en_XX", **{"zh-hant": "zh_CN"}, ja="ja_XX", ko="ko_KR", es="es_XX")  # only zh_CN
MAD = dict(en="<2en>", **{"zh-hant": "<2zh_Hant>"}, ja="<2ja>", ko="<2ko>", es="<2es>")

SPEC = {
    "nllb-600m": dict(kind="hf_tok", ct2=Path("models/nllb-600m"), tok=Path("models/nllb-600m"), codes=NLLB, style="nllb"),
    "nllb-1.3b": dict(kind="hf_tok", ct2=H / "nllb-200-distilled-1.3B-ct2-int8", tok=H / "nllb-200-distilled-1.3B-ct2-int8", codes=NLLB, style="nllb"),
    "m2m100-418m": dict(kind="hf_tok", ct2=H / "m2m100_418M-ct2", tok=H / "m2m100_418M", codes=M2M, style="m2m"),
    "mbart50-610m": dict(kind="hf_tok", ct2=H / "mbart-large-50-many-to-many-mmt-ct2", tok=H / "mbart-large-50-many-to-many-mmt", codes=MBART, style="mbart"),
    "madlad-3b": dict(kind="spm", ct2=H / "madlad400-3b-ct2", spm=H / "madlad400-3b-ct2/sentencepiece.model", codes=MAD, style="madlad", beam=1, per_dir=50),
    # OPUS-MT: one model per pair; filled in by opus_spec()
}
OPUS = {  # direction -> (ct2 dir, tokenizer dir, target prefix token or None)
    "en-zh_TW": (H / "opus-mt-en-zh-ct2", H / "opus-mt-en-zh", ">>cmn_Hant<<"),
    "en-es_MX": (H / "opus-mt-en-es-ct2", H / "opus-mt-en-es", None),
    "zh_TW-en": (Path("models/opus-zh-en"), None, None),  # already CT2, raw spm files
}

SENT = re.compile(r"(?<=[.!?…])[\"”’)\]]*\s+(?=\S)")
SENT_ZH = re.compile(r"(?<=[。！？])")


def split(text, src):
    """Return list of lines, each a list of sentences."""
    out = []
    for line in text.split("\n"):
        if not line.strip():
            out.append([]); continue
        parts = SENT_ZH.split(line) if src != "en" else SENT.split(line)
        out.append([p.strip() for p in parts if p.strip()])
    return out


def join(lines, tgt):
    sep = "" if tgt in ("zh-hant", "ja") else " "
    return "\n".join(sep.join(s) for s in lines)


class Engine:
    def __init__(self, name, spec):
        self.name, self.s = name, spec
        self.tr = ctranslate2.Translator(str(spec["ct2"]), device="cpu", compute_type="int8", intra_threads=THREADS)
        if spec["kind"] == "hf_tok":
            self.tok = AutoTokenizer.from_pretrained(str(spec["tok"]))
        elif spec["kind"] == "spm":
            self.sp = spm.SentencePieceProcessor(model_file=str(spec["spm"]))
        elif spec["kind"] == "opus":
            d = spec.get("tok") or spec["ct2"]
            self.src = spm.SentencePieceProcessor(model_file=str(d / "source.spm"))
            self.tgt = spm.SentencePieceProcessor(model_file=str(d / "target.spm"))

    def batch(self, sents, src, tgt):
        s, st = self.s, self.s["style"] if "style" in self.s else "opus"
        if st in ("nllb", "m2m", "mbart"):
            self.tok.src_lang = s["codes"][src]
            toks = [self.tok.convert_ids_to_tokens(self.tok.encode(x)) for x in sents]
            tp = s["codes"][tgt]
            tp = [[self.tok.lang_code_to_token[tp]] if hasattr(self.tok, "lang_code_to_token") else [tp]] * len(sents)
            res = self.tr.translate_batch(toks, target_prefix=tp, **self.dec(toks))
            return [self.tok.decode(self.tok.convert_tokens_to_ids(r.hypotheses[0][1:]), skip_special_tokens=True) for r in res]
        if st == "madlad":
            toks = [[s["codes"][tgt]] + self.sp.encode(x, out_type=str) for x in sents]
            res = self.tr.translate_batch(toks, **self.dec(toks))
            return [self.sp.decode(r.hypotheses[0]) for r in res]
        # opus: raw Marian sentencepiece, optional target-language token, explicit </s>
        pre = [self.s["prefix"]] if self.s.get("prefix") else []
        toks = [pre + self.src.encode(x, out_type=str) + ["</s>"] for x in sents]
        res = self.tr.translate_batch(toks, **self.dec(toks))
        return [self.tgt.decode(r.hypotheses[0]) for r in res]

    def dec(self, toks):
        """Cap output at 3x the longest input sentence (+16) so a looping model cannot run away."""
        cap = min(512, 3 * max(len(t) for t in toks) + 16)
        return dict(max_decoding_length=cap, beam_size=self.s.get("beam", 4))

    def segment(self, text, src, tgt):
        lines = split(text, src)
        flat = [x for l in lines for x in l]
        outs = iter(self.batch(flat, src, tgt) if flat else [])
        return join([[next(outs) for _ in l] for l in lines], tgt), len(flat)


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def src_of(direction):
    return "en" if direction.startswith("en-") else "zh-hant"


def run(name, spec, corpus, limit=None):
    path = OUT / (name + ".jsonl")
    done = {(r["direction"], r["id"]) for r in (rows(path) if path.exists() else [])}
    eng = Engine(name, spec)
    eng.segment("Please wait by the entrance after the doors open.", "en", "ja")  # warm-up
    todo = [r for r in corpus if (r["direction"], r["id"]) not in done][:limit]
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(todo, 1):
            t = time.perf_counter()
            out, n = eng.segment(r["source"], src_of(r["direction"]), r["target_lang"])
            f.write(json.dumps({**r, "requested_model": name, "served_model": name, "translation": out,
                                "wall_s": time.perf_counter() - t, "sentences": n, "device": "cpu-int8",
                                "threads": THREADS}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0:
                print(name, i, "/", len(todo), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    corpus = rows(ROOT / "data/forward.jsonl") + rows(ROOT / "data/reverse.jsonl")
    OUT.mkdir(exist_ok=True)
    for name in a.models:
        try:
            if name == "opus-mt":
                for d, (ct2d, tokd, pre) in OPUS.items():
                    sub = [r for r in corpus if r["direction"] == d]
                    run("opus-mt", dict(kind="opus", ct2=ct2d, tok=tokd, prefix=pre), sub, a.limit)
            else:
                sub = corpus
                if SPEC[name].get("per_dir"):  # fixed subset: first N ids per direction, same for every model
                    seen = {}
                    sub = [r for r in corpus if seen.setdefault(r["direction"], []).append(r["id"]) or len(seen[r["direction"]]) <= SPEC[name]["per_dir"]]
                run(name, SPEC[name], sub, a.limit)
        except Exception as exc:
            print("SKIP", name, repr(exc)[:300], flush=True)


if __name__ == "__main__":
    main()
