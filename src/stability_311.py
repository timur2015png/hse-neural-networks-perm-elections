"""Reproduce saved V-selected checkpoints and test interpretation stability.

No T labels or T metrics are used here. Ranges are seed ranges, not CIs.
"""
from pathlib import Path
import csv, itertools,json
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from run_python_extension import transform,predict,export_weights,metrics,write_csv,FEATURES

ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'data'/'perm_data.json').read_text(encoding='utf-8'))['rows']
xo=np.array([[r[k] for k in FEATURES] for r in rows if r['split']=='O']);yo=np.array([r['vote_share'] for r in rows if r['split']=='O'])
xv=np.array([[r[k] for k in FEATURES] for r in rows if r['split']=='V']);yv=np.array([r['vote_share'] for r in rows if r['split']=='V'])
xs=MinMaxScaler((-1,1)).fit(xo);ys=MinMaxScaler((-1,1)).fit(yo.reshape(-1,1));z=transform(xs,xo);target=ys.transform(yo.reshape(-1,1)).ravel()
with (ROOT/'results'/'python_runs.csv').open(encoding='utf-8-sig') as f:runs=[r for r in csv.DictReader(f) if r['architecture']=='3-1-1']
curves=[];imps=[];weights=[]
for r in runs:
    seed=int(r['seed']);epoch=int(r['best_epoch'])
    model=MLPRegressor(hidden_layer_sizes=(1,),activation='tanh',solver='adam',alpha=0.,learning_rate_init=.01,batch_size=len(xo),shuffle=False,random_state=seed,max_iter=1,early_stopping=False,tol=0.,n_iter_no_change=1001)
    for _ in range(epoch):model.partial_fit(z,target)
    base=metrics(yv,predict(model,xs,ys,xv))['mae'];assert abs(base-float(r['V_mae']))<1e-9
    weights.append(export_weights(model,xs,ys,seed,epoch))
    for j,feature in enumerate(FEATURES):
        vals=[]
        for perm in itertools.permutations(range(len(xv))):
            altered=xv.copy();altered[:,j]=xv[list(perm),j]
            vals.append(metrics(yv,predict(model,xs,ys,altered))['mae']-base)
        imps.append(dict(seed=seed,feature=feature,mean_delta_mae=float(np.mean(vals))))
    for head in [0,1]:
        for age in [35,40,45,50,55,60,65]:curves.append(dict(seed=seed,age=age,regional_head=head,prediction=float(predict(model,xs,ys,[[age,head,0]])[0])))
write_csv(ROOT/'results'/'importance_seed_stability.csv',imps);write_csv(ROOT/'results'/'scenarios_seed_stability.csv',curves)
(ROOT/'models'/'python_311_repeats.json').write_text(json.dumps(weights,indent=2)+'\n',encoding='utf-8')
summary={}
for f in FEATURES:
    a=[r['mean_delta_mae'] for r in imps if r['feature']==f];summary[f]=dict(min=min(a),max=max(a),median=float(np.median(a)))
summary['head_top_in_seeds']=sum(max((r for r in imps if r['seed']==seed),key=lambda r:r['mean_delta_mae'])['feature']=='regional_head' for seed in range(10))
summary['all_checkpoints_reproduced']=True
(ROOT/'results'/'stability_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
