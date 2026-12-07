"""Score PLaMo 3 Translate 0.8B Spanish outputs on 512 GFL2 story lines against the official Spanish client text.
in: private/game_dialogue/{es-output-1.json, official/es/*.js}; out: gfl_es_scores.json (scores only, no text)."""
import json, re, sys
B = 'private/game_dialogue/'
out = json.load(open(B + 'es-output-1.json', encoding='utf8'))
refs = {}
def ref(book, ch, ln):
    if book not in refs:
        try:
            t = open(f'{B}official/es/{book}.js', encoding='utf8').read()
            refs[book] = json.loads(t[t.index('(') + 1:t.rindex(')')])
        except FileNotFoundError:
            refs[book] = None
    d = refs[book]
    return d and d['ch'].get(str(ch), {}).get('l', {}).get(str(ln))
rows = [(r, ref(r['book'], r['chapter'], r['line'])) for r in out]
have = [(r, x) for r, x in rows if x]
print('lines', len(rows), 'with official reference', len(have))
from comet.models import str2model
from sacrebleu.metrics import CHRF
M='models/'
m = str2model['regression_metric'].load_from_checkpoint(checkpoint_path=M+'comet-wmt22-da/checkpoints/model.ckpt', pretrained_model=M+'xlm-roberta-large', load_pretrained_weights=False, strict=False)
data = [{'src': r['cn'], 'mt': r['output'], 'ref': x} for r, x in have]
pred = m.predict(data, batch_size=16, gpus=0, progress_bar=False)
chrf = CHRF().corpus_score([r['output'] for r, _ in have], [[x for _, x in have]]).score
cats = {}
for (r, _), s in zip(have, pred.scores): cats.setdefault(r['category'], []).append(s)
res = {'model': 'plamo-3-translate-0.8b Q4_K_M', 'target': 'es', 'lines': len(rows), 'with_reference': len(have),
       'comet_mean': sum(pred.scores) / len(pred.scores), 'chrf': chrf,
       'comet_by_category': {k: [len(v), sum(v) / len(v)] for k, v in cats.items()},
       'seconds_mean': sum(r['seconds'] for r in out) / len(out),
       'segment_scores': [[r['book'], r['chapter'], r['line'], s] for (r, _), s in zip(have, pred.scores)]}
json.dump(res, open('gfl_es_scores.json', 'w', encoding='utf8'), indent=1)
print({k: v for k, v in res.items() if k != 'segment_scores'})
