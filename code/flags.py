"""Screen the actual companion outputs using Windows ELS and installed OpenCC tables."""
import argparse
import ctypes as c
import hashlib
import importlib.util
import json
import re
import unicodedata as ud
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = ["index-2b-q4", "hy-mt2", "plamo-2b", "plamo-0.8b", "index-9b"]
P, U = c.c_void_p, c.c_uint32


class EnumOptions(c.Structure):
    _fields_ = [("size", c.c_size_t), ("filters", P * 7), ("guid", P), ("flags", U)]


class DataRange(c.Structure):
    _fields_ = [("start", U), ("end", U), ("description", P), ("description_length", U),
                ("data", P), ("data_size", U), ("content_type", P), ("actions", P),
                ("action_count", U), ("display_names", P)]


class PropertyBag(c.Structure):
    _fields_ = [("size", c.c_size_t), ("ranges", c.POINTER(DataRange)), ("count", U),
                ("service_data", P), ("service_size", U), ("caller_data", P),
                ("caller_size", U), ("context", P)]


class LanguageDetector:
    """Microsoft's local Extended Linguistic Services returns tags in relevance order."""
    def __init__(self):
        self.dll = c.WinDLL("elscore")
        self.dll.MappingGetServices.argtypes = [c.POINTER(EnumOptions), c.POINTER(P), c.POINTER(U)]
        self.dll.MappingRecognizeText.argtypes = [P, c.c_wchar_p, U, U, P, c.POINTER(PropertyBag)]
        self.dll.MappingFreePropertyBag.argtypes = [c.POINTER(PropertyBag)]
        self.dll.MappingFreeServices.argtypes = [P]
        guid = c.create_string_buffer(uuid.UUID("CF7E00B1-909B-4D95-A8F4-611F7C377702").bytes_le)
        opts = EnumOptions(size=c.sizeof(EnumOptions), guid=c.cast(guid, P))
        self.service, count = P(), U()
        hr = self.dll.MappingGetServices(c.byref(opts), c.byref(self.service), c.byref(count))
        if hr < 0 or count.value != 1:
            raise RuntimeError(f"Windows language detection unavailable: {hr}, {count.value}")

    @lru_cache(maxsize=12000)
    def detect(self, text):
        if not text:
            return ""
        bag = PropertyBag(size=c.sizeof(PropertyBag))
        hr = self.dll.MappingRecognizeText(self.service, text, len(text.encode("utf-16-le")) // 2,
                                          0, None, c.byref(bag))
        if hr < 0:
            return ""
        try:
            if bag.count:
                first = bag.ranges[0]
                return c.string_at(first.data, first.data_size).decode("utf-16-le").split("\0")[0].lower()
            return ""
        finally:
            self.dll.MappingFreePropertyBag(c.byref(bag))

    def close(self):
        self.dll.MappingFreeServices(self.service)


def simplified_only():
    dictionary = Path(importlib.util.find_spec("opencc").origin).parent / "dictionary"
    def mappings(name):
        out = {}
        with (dictionary / name).open(encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    source, targets = line.rstrip("\n").split("\t")
                    out[source] = targets.split()
        return out
    st, ts = mappings("STCharacters.txt"), mappings("TSCharacters.txt")
    traditional = set(ts) | set(mappings("TWVariantsRev.txt")) | {t for opts in st.values() for t in opts}
    convert = c.WinDLL("kernel32").LCMapStringEx
    convert.argtypes = [c.c_wchar_p,U,c.c_wchar_p,c.c_int,c.c_wchar_p,c.c_int,P,P,c.c_ssize_t]
    def windows_changes(ch):
        buf = c.create_unicode_buffer(10)
        units = len(ch.encode("utf-16-le")) // 2
        if not convert("zh-TW",0x04000000,ch,units,buf,10,None,None,0):
            raise OSError("LCMapStringEx failed for " + ch)
        return buf.value != ch
    return {s for s in st if len(s) == 1 and s not in traditional and windows_changes(s)}


def normalized(s):
    return "".join(ch for ch in ud.normalize("NFKC", s).casefold() if ch.isalnum())


def scripts(s):
    count = Counter()
    for ch in ud.normalize("NFKC", s):
        if not ch.isalpha():
            continue
        name = ud.name(ch, "")
        script = next((v for k,v in [("CJK","han"),("HIRAGANA","kana"),("KATAKANA","kana"),
                                      ("HANGUL","hangul"),("LATIN","latin")] if k in name), "other")
        count[script] += 1
    return count


def classify(row, detector, simplified):
    out, src, ref = (row[k] for k in ("translation","source","reference"))
    target = row["target_lang"]
    lang = detector.detect(out).split("-")[0]
    ref_lang = detector.detect(ref).split("-")[0]
    o, s, r = map(normalized, (out,src,ref))
    flags = []
    if not out.strip():
        flags.append("empty")
    if o and o == s:
        flags.append("echo_exact")
    elif len(s) >= 24 and s in o and s not in r:
        flags.append("echo_embedded")
    counts = scripts(out)
    n = counts.total()
    h,k,g,l = (counts[key] for key in ("han","kana","hangul","latin"))
    non_chinese_cjk = k+g >= 2 and (k+g)/max(1,n) >= 0.12
    screen_han = target == "zh-hant" and not non_chinese_cjk
    simple = "".join(sorted(set(out) & simplified)) if screen_han else ""
    if screen_han and re.search(r"(什|怎|這|这|那|多|要|幹|干)么",out) and "么" not in simple:
        simple += "么"
    if simple:
        flags.append("simplified")
    cantonese = re.findall(r"[嘅喺咗佢嗰冇乜咁噉啲嘢搵睇嚟俾㗎攞畀啱諗咩哋唔喎嘥]|呢個|呢度|而家|點樣|搞掂|(?:我|你|佢)聽講(?!課|座)|點解(?!除|決|析|釋|說|碼)|係咪|(?:我|你|真|都|就|淨|無論|的)係(?!數)",out) if screen_han else []
    if cantonese:
        flags.append("cantonese")
    wrong = False
    if target == "zh-hant":
        wrong = (n >= 4 and h == 0) or non_chinese_cjk or bool(cantonese)
        wrong |= l >= 12 and h < 0.15*n
    elif target == "ja":
        wrong = (n >= 4 and h+k == 0) or (g >= 2 and g/max(1,n) >= 0.12)
        wrong |= k == 0 and h >= 3
        wrong |= l >= 12 and h+k < 0.15*n
    elif target == "ko":
        wrong = (n >= 4 and g == 0) or (k >= 2 and k/max(1,n) >= 0.12)
        wrong |= l >= 12 and g < 0.15*n
    else:
        wrong = n >= 4 and l < n * 0.5
        wrong |= lang not in ("",target) and l >= 8 and len(re.findall(r"[^\W\d_]+",out)) >= 3
    if wrong and o != r:
        flags.append("language")
    return dict(flags=flags, els=lang, reference_els=ref_lang, simplified_characters=simple, cantonese_markers=sorted(set(cantonese)),
                exact_echo_matches_reference=bool("echo_exact" in flags and s == r))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    detector, simplified = LanguageDetector(), simplified_only()
    assert detector.detect("The meeting will take place on Wednesday.").startswith("en")
    assert detector.detect("Las personas pueden llegar por la mañana.").startswith("es")
    assert "国" in simplified and not (set("國后群床峰雇") & simplified)
    fixes_path = ROOT / "flag_review.json"
    overrides = json.loads(fixes_path.read_text(encoding="utf-8")) if fixes_path.exists() else {}
    used, flags, review = set(), [], []
    for model in MODELS:
        path = ROOT / "outputs" / (model+".jsonl")
        if args.preview and not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                signal = classify(row,detector,simplified)
                result = dict(model=model,direction=row["direction"],id=row["id"],**signal)
                marker = "|".join([model,row["direction"],row["id"]])
                if marker in overrides:
                    correction = overrides[marker]
                    if correction["output_sha256"] == hashlib.sha256(row["translation"].encode()).hexdigest():
                        result["flags"] = [x for x in result["flags"] if x not in correction["remove"]]
                        result["flags"].extend(correction.get("add",[]))
                        result["review"] = correction["reason"]
                        used.add(marker)
                flags.append(result)
                if (signal["flags"] or (row["target_lang"] in ("en","es") and signal["els"] != row["target_lang"])):
                    review.append({**result,**{k:row[k] for k in ("source","reference","translation")}})
    with (ROOT/"data/forward.jsonl").open(encoding="utf-8") as f:
        target_references = [r for r in map(json.loads,f) if r["direction"]=="en-zh_TW"]
    ref_hits = []
    for r in target_references:
        check = classify({**r,"translation":r["reference"]},detector,simplified)
        if check["simplified_characters"] or check["cantonese_markers"]:
            ref_hits.append(r["id"])
    detector.close()
    dest = ROOT / "run" / "flag-candidates.jsonl"
    with dest.open("w",encoding="utf-8",newline="\n") as f:
        for r in review:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print("Screened",len(flags),"outputs,",len(review),"review candidates; flags",Counter(x for r in flags for x in r["flags"]))
    if not args.preview:
        assert len(flags) == 5000
        if used != overrides.keys():
            print("Changed outputs retain automatic flags; review these keys:",sorted(overrides.keys()-used))
        with (ROOT / "outputs/flags.jsonl").open("w",encoding="utf-8",newline="\n") as f:
            for r in flags:
                f.write(json.dumps(r,ensure_ascii=False)+"\n")
        audit = dict(outputs=len(flags), candidates=len(review), contextual_overrides=len(used),
                     unmatched_overrides=sorted(overrides.keys()-used), tw_references=len(target_references),
                     tw_reference_script_or_variety_hits=ref_hits)
        (ROOT/"run/flag-audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
