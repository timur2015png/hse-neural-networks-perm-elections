"""Actual Python replication and comparison; selection uses V only.

Run: python src/run_python_extension.py
Outputs are local; no network requests, source-data edits or publication.
"""
from pathlib import Path
import argparse, copy, csv, hashlib, itertools, json, platform
import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression

FEATURES=['age','regional_head','previous_perm_campaigns']
def metrics(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    return {'mae':float(np.mean(np.abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2))),
            'max_abs':float(np.max(np.abs(y-p)))}
def write_csv(path,records):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def transform(xs,X):return np.tanh(xs.transform(np.asarray(X,dtype=float)))
def predict(model,xs,ys,X):
    return ys.inverse_transform(model.predict(transform(xs,X)).reshape(-1,1)).ravel()
def export_weights(model,xs,ys,seed,epoch):
    return dict(seed=seed,epoch=epoch,input_tanh=True,hidden_activation='tanh',output_activation='identity',
                x_scale=xs.scale_.tolist(),x_min=xs.min_.tolist(),
                y_scale=float(ys.scale_[0]),y_min=float(ys.min_[0]),
                coefs=[c.tolist() for c in model.coefs_],intercepts=[b.tolist() for b in model.intercepts_])
def predict_weights(weights,X):
    a=np.asarray(X,dtype=float)*np.asarray(weights['x_scale'])+np.asarray(weights['x_min'])
    a=np.tanh(a)
    for i,(w,b) in enumerate(zip(weights['coefs'],weights['intercepts'])):
        a=a@np.asarray(w)+np.asarray(b)
        if i<len(weights['coefs'])-1:a=np.tanh(a)
    return (a.ravel()-weights['y_min'])/weights['y_scale']
def main(root,seeds=10,epochs=1000):
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True);(root/'models').mkdir(exist_ok=True)
    source=root/'data'/'perm_data.json';data=json.loads(source.read_text(encoding='utf-8'));rows=data['rows']
    X=np.array([[r[k] for k in FEATURES] for r in rows],dtype=float);y=np.array([r['vote_share'] for r in rows])
    masks={s:np.array([r['split']==s for r in rows]) for s in ['O','V','T']}
    assert {s:int(m.sum()) for s,m in masks.items()}=={'O':17,'V':4,'T':5}
    xo,yo=X[masks['O']],y[masks['O']];xv,yv=X[masks['V']],y[masks['V']]
    xs=MinMaxScaler(feature_range=(-1,1)).fit(xo);ys=MinMaxScaler(feature_range=(-1,1)).fit(yo.reshape(-1,1))
    assert np.array_equal(xs.data_min_,xo.min(axis=0)) and np.array_equal(xs.data_max_,xo.max(axis=0))
    z=transform(xs,xo);v=transform(xs,xv);target=ys.transform(yo.reshape(-1,1)).ravel()
    runs=[];histories=[];best_by_arch={};winners={}
    for hidden in [(),(1,),(2,)]:
        name='3-'+('-'.join(map(str,hidden))+'-' if hidden else '')+'1'
        best_by_arch[name]=None
        for seed in range(seeds):
            model=MLPRegressor(hidden_layer_sizes=hidden,activation='tanh',solver='adam',alpha=0.,
                               learning_rate_init=.01,batch_size=len(xo),shuffle=False,random_state=seed,
                               max_iter=1,early_stopping=False,tol=0.,n_iter_no_change=epochs+1)
            best=None
            for epoch in range(1,epochs+1):
                model.partial_fit(z,target)
                if epoch%10:continue
                po=predict(model,xs,ys,xo);pv=predict(model,xs,ys,xv)
                eo,ev=metrics(yo,po),metrics(yv,pv)
                histories.append(dict(architecture=name,seed=seed,epoch=epoch,O_mae=eo['mae'],V_mae=ev['mae'],O_rmse=eo['rmse'],V_rmse=ev['rmse']))
                key=(ev['mae'],epoch,seed)
                if best is None or key<best['key']:
                    best=dict(key=key,model=copy.deepcopy(model),epoch=epoch,seed=seed,O=eo,V=ev)
            assert best is not None
            record=dict(architecture=name,seed=seed,best_epoch=best['epoch'],O_mae=best['O']['mae'],V_mae=best['V']['mae'],O_rmse=best['O']['rmse'],V_rmse=best['V']['rmse'])
            runs.append(record)
            if best_by_arch[name] is None or best['key']<best_by_arch[name]['key']:best_by_arch[name]=best
        winners[name]=best_by_arch[name]
        print('TRAINED',name,'best V MAE',round(winners[name]['V']['mae'],6),flush=True)
    # Pick the matching 3–1–1 architecture for the main implementation comparison.
    # The other architectures are reported as additional experiments, not silently substituted.
    chosen=winners['3-1-1'];model=chosen['model'];weights=export_weights(model,xs,ys,chosen['seed'],chosen['epoch'])
    assert np.allclose(predict_weights(weights,X),predict(model,xs,ys,X),rtol=1e-11,atol=1e-11)
    (root/'models'/'python_311_weights.json').write_text(json.dumps(weights,indent=2)+'\n',encoding='utf-8')
    # All selections above use O/V. Only now produce held-out comparisons.
    comparisons=[];predictions=[]
    for name,chosen_arch in winners.items():
        for split in ['O','V','T']:
            m=masks[split];p=predict(chosen_arch['model'],xs,ys,X[m]);e=metrics(y[m],p)
            comparisons.append(dict(model='Python '+name,split=split,seed=chosen_arch['seed'],epoch=chosen_arch['epoch'],**e))
            for idx,pr in zip(np.flatnonzero(m),p):predictions.append(dict(model='Python '+name,split=split,name=rows[idx]['name'],year=rows[idx]['year'],actual=float(y[idx]),prediction=float(pr),abs_error=float(abs(y[idx]-pr))))
    for name,predictor in [('Среднее O',lambda x:np.repeat(yo.mean(),len(x))),('Линейная регрессия',LinearRegression().fit(xo,yo).predict)]:
        for split in ['O','V','T']:
            m=masks[split];p=predictor(X[m]);comparisons.append(dict(model=name,split=split,seed='',epoch='',**metrics(y[m],p)))
    with (root/'data'/'neurosimulator_test_2025.csv').open(encoding='utf-8-sig') as f:ns=list(csv.DictReader(f))
    ns_actual=np.array([float(r['actual_percent']) for r in ns]);ns_pred=np.array([float(r['predicted_percent']) for r in ns])
    assert np.allclose(ns_actual,y[masks['T']])
    comparisons.append(dict(model='Нейросимулятор 3-1-1',split='T',seed='',epoch=40,**metrics(ns_actual,ns_pred)))
    # Exact enumeration on four validation examples; 24 permutations, not a CI.
    importance=[];importance_raw=[]
    for split,repeats in [('V',24),('O',100)]:
        m=masks[split];xx=X[m];yy=y[m];base=metrics(yy,predict(model,xs,ys,xx))['mae']
        rng=np.random.default_rng(42)
        permutations=list(itertools.permutations(range(len(xx)))) if split=='V' else [tuple(rng.permutation(len(xx))) for _ in range(repeats)]
        for j,feature in enumerate(FEATURES):
            deltas=[]
            for k,perm in enumerate(permutations):
                altered=xx.copy();altered[:,j]=xx[list(perm),j]
                delta=metrics(yy,predict(model,xs,ys,altered))['mae']-base;deltas.append(delta)
                importance_raw.append(dict(split=split,feature=feature,permutation=k,delta_mae=delta))
            importance.append(dict(split=split,feature=feature,base_mae=base,mean_delta_mae=float(np.mean(deltas)),min_delta_mae=float(np.min(deltas)),max_delta_mae=float(np.max(deltas)),permutations=len(deltas)))
    # Fixed-weight virtual experiments. These rows are never used for training.
    scenario=[]
    with (root/'data'/'neurosimulator_scenarios.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            age=int(r['age'])
            for head in [0,1]:
                py=float(predict(model,xs,ys,[[age,head,0]])[0]);ns=float(r[f'prediction_head_{head}'])
                subset=xo[(xo[:,1]==head)&(xo[:,2]==0),0]
                scenario.append(dict(age=age,regional_head=head,previous_perm_campaigns=0,neurosimulator=ns,python=py,
                                     within_conditional_age_range=bool(len(subset) and subset.min()<=age<=subset.max())))
    sensitivity=[]
    missing=np.array([r.get('age_imputed',False) for r in rows],dtype=bool);assert missing.sum()==2
    assert {r['name'] for r,flag in zip(rows,missing) if flag}=={'Ильиных Владимир Владимирович','Новиков Александр Михайлович'}
    for alternative in [40.,60.]:
        changed=X.copy();changed[missing,0]=alternative
        # Descriptive input perturbation of frozen model, not re-training and not biological truth.
        pp=predict(model,xs,ys,changed[missing]);original=predict(model,xs,ys,X[missing])
        sensitivity.append(dict(age_replacement=alternative,mean_abs_prediction_change=float(np.mean(np.abs(pp-original)))))
    summary=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
                 features=FEATURES,seeds=list(range(seeds)),epochs=epochs,check_every=10,selection='minimum V MAE over checkpoints; matching architecture 3-1-1 retained for main comparison',
                 selected_seed=chosen['seed'],selected_epoch=chosen['epoch'],learning_rate=.01,alpha=0.,optimizer='Adam',input_tanh=True,output='linear',
                 preprocessing='MinMaxScaler(-1,1) fitted on O only; tanh applied to scaled inputs; y scaling fitted on O only; no clipping',
                 limitation='T was inspected in prior NeuroSimulator work; V has one campaign; same architecture does not imply same optimizer, scaling internals or weights.',
                 test_python=next(r for r in comparisons if r['model']=='Python 3-1-1' and r['split']=='T'),test_neurosimulator=metrics(ns_actual,ns_pred),
                 training_prior_participations_max=float(xo[:,2].max()),test_prior_participations_max=float(X[masks['T'],2].max()),imputed_rows=int(missing.sum()),
                 age_input_perturbation=sensitivity)
    for name,records in [('python_runs.csv',runs),('python_learning_curves.csv',histories),('model_comparison.csv',comparisons),('python_predictions.csv',predictions),('permutation_importance.csv',importance),('permutation_importance_raw.csv',importance_raw),('scenarios_comparison.csv',scenario)]:write_csv(out/name,records)
    (out/'python_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--seeds',type=int,default=10);p.add_argument('--epochs',type=int,default=1000);a=p.parse_args();main(a.root,a.seeds,a.epochs)
