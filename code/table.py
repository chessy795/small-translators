import json,sys,statistics as st
from collections import defaultdict
from pathlib import Path
D=['en-zh_TW','en-ja_JP','en-ko_KR','en-es_MX','zh_TW-en']
S=defaultdict(list); T=defaultdict(list)
for p in [Path('outputs/first_pass/scores.jsonl')]+sorted(Path('outputs').glob('scores-*.jsonl')):
    for l in open(p,encoding='utf8'):
        r=json.loads(l); S[r['model'],r['direction']].append(r['comet'])
for p in list(Path('outputs/first_pass').glob('*.jsonl'))+list(Path('outputs').glob('*.jsonl')):
    if p.name.startswith('scores') or p.name.startswith('flag'): continue
    for l in open(p,encoding='utf8'):
        r=json.loads(l)
        if 'requested_model' in r: T[r['requested_model'],r['direction']].append(r['wall_s'])
ms=sorted({m for m,_ in S}, key=lambda m:-st.mean(st.mean(S[m,d]) for d in D if S[m,d]))
print('model'.ljust(20)+''.join(d.ljust(14) for d in D)+'mean s/seg')
for m in ms:
    print(m.ljust(20)+''.join((f"{st.mean(S[m,d]):.4f}" if S[m,d] else '  —').ljust(14) for d in D)+f"{st.mean([x for d in D for x in T[m,d]]):.2f}")
