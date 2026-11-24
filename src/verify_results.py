"""Check dataset integrity and the reported metrics without training a new model."""
from pathlib import Path
import csv,json,statistics

ROOT=Path(__file__).resolve().parents[1]
d=json.loads((ROOT/'data'/'perm_data.json').read_text(encoding='utf-8'))['rows']
assert len(d)==26 and len({(r['year'],r['name']) for r in d})==26
assert {s:sum(r['split']==s for r in d) for s in ['O','V','T']}=={'O':17,'V':4,'T':5}
assert statistics.median(r['age_observed'] for r in d if r['split']=='O' and r['age_observed'] is not None)==51
for r in d:
    assert 0<=r['vote_share']<=100
    assert r['previous_perm_campaigns']==sum(x['year']<r['year'] and x['name'].replace('ё','е')==r['name'].replace('ё','е') for x in d)
    if r['age_imputed']:assert r['age']==51 and r['age_observed'] is None
for y in {r['year'] for r in d}:assert len({r['split'] for r in d if r['year']==y})==1
with (ROOT/'results'/'test_2025.csv').open(encoding='utf-8-sig') as f:pred=list(csv.DictReader(f))
errors=[abs(float(r['actual_percent'])-float(r['predicted_percent'])) for r in pred]
assert abs(sum(errors)/len(errors)-3.372)<1e-9
assert abs(max(errors)-7.7769)<1e-9
for r in pred:
    source=next(x for x in d if x['year']==2025 and x['name']==r['candidate'])
    assert source['vote_share']==float(r['actual_percent'])
print('PASS: splits, campaign boundaries, age imputation, chronology, targets; MAE=3.372 pp')
