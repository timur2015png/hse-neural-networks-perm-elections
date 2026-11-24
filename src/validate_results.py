"""Independent forward-pass and result checks using only the standard library."""
from pathlib import Path
import csv,hashlib,itertools,json,math,statistics
root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/'results'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=json.loads((root/'data'/'perm_data.json').read_text(encoding='utf-8'))['rows']
w=json.loads((root/'models'/'python_311_weights.json').read_text())
s=json.loads((root/'results'/'python_summary.json').read_text(encoding='utf-8'))
features=['age','regional_head','previous_perm_campaigns']
def predict(x):
    a=[math.tanh(v*scale+offset) for v,scale,offset in zip(x,w['x_scale'],w['x_min'])]
    for i,(matrix,bias) in enumerate(zip(w['coefs'],w['intercepts'])):
        a=[sum(a[j]*matrix[j][k] for j in range(len(a)))+bias[k] for k in range(len(bias))]
        if i<len(w['coefs'])-1:a=[math.tanh(v) for v in a]
    return (a[0]-w['y_min'])/w['y_scale']
assert {k:sum(r['split']==k for r in rows) for k in ['O','V','T']}=={'O':17,'V':4,'T':5}
assert hashlib.sha256((root/'data'/'perm_data.json').read_bytes()).hexdigest()==s['source_sha256']
saved=[r for r in read('python_predictions.csv') if r['model']=='Python 3-1-1']
assert len(saved)==26
for r in rows:
    p=predict([r[k] for k in features])
    q=next(q for q in saved if q['name']==r['name'] and int(q['year'])==r['year'])
    assert abs(p-float(q['prediction']))<1e-10
test=[r for r in rows if r['split']=='T']
errors=[abs(predict([r[k] for k in features])-r['vote_share']) for r in test]
assert abs(statistics.mean(errors)-s['test_python']['mae'])<1e-10
assert abs(math.sqrt(statistics.mean(e*e for e in errors))-s['test_python']['rmse'])<1e-10
v=[r for r in rows if r['split']=='V'];x=[[r[k] for k in features] for r in v]
base=statistics.mean(abs(predict(a)-r['vote_share']) for a,r in zip(x,v))
pi=read('permutation_importance.csv')
for j,f in enumerate(features):
    scores=[]
    for perm in itertools.permutations(range(4)):
        altered=[a[:] for a in x]
        for i in range(4):altered[i][j]=x[perm[i]][j]
        scores.append(statistics.mean(abs(predict(a)-r['vote_share']) for a,r in zip(altered,v))-base)
    q=next(q for q in pi if q['split']=='V' and q['feature']==f)
    assert abs(statistics.mean(scores)-float(q['mean_delta_mae']))<1e-10
missing=[r for r in rows if bool(r['age_imputed'])]
assert len(missing)==2
for item in s['age_input_perturbation']:
    changes=[]
    for r in missing:
        a=[r[k] for k in features];b=a[:];b[0]=item['age_replacement']
        changes.append(abs(predict(a)-predict(b)))
    assert abs(statistics.mean(changes)-item['mean_abs_prediction_change'])<1e-10
for f in features:
    values=[r[f] for r in rows if r['split']=='O'];j=features.index(f)
    assert abs(w['x_scale'][j]-2/(max(values)-min(values)))<1e-10
    assert abs(w['x_min'][j]-(-1-min(values)*w['x_scale'][j]))<1e-10
print('PASS: 26 predictions, split, source hash, O-only scaling, T metrics, exact V importance, two imputed rows and sensitivity')
