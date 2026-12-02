"""Reproducible vote-share regression; run from any working directory.

Model selection uses V only. T is evaluated after all weights are frozen.
Packages may be installed in ./packages without changing the system environment.
"""
from pathlib import Path
import os, sys, json, csv, hashlib, itertools, platform
R = Path(__file__).resolve().parents[1]
if (R/'packages').exists(): sys.path.insert(0,str(R/'packages'))
os.environ['KERAS_BACKEND']='torch'
os.environ['KERAS_TORCH_DEVICE']='cpu'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('KERAS_HOME',str(R/'.keras'))
import numpy as np
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
import keras

DATA=R/'data'
OUT=R/'results'; OUT.mkdir(exist_ok=True)
(R/'models').mkdir(exist_ok=True)
def load(split):
    a=np.loadtxt(DATA/f'{split}_4_inputs.csv',delimiter=',',skiprows=1)
    return a[:,:4].astype('float32'),a[:,4:].astype('float32')
Xo,yo=load('O'); Xv,yv=load('V')
assert len(Xo)==17 and len(Xv)==4
# Диапазоны масштабирования определяем только по обучающим данным O.
xmin=Xo.min(0); xmax=Xo.max(0); ymin=float(yo.min()); ymax=float(yo.max())
def sx(x): return (2*(x-xmin)/(xmax-xmin)-1).astype('float32')
def sy(y): return (2*(y-ymin)/(ymax-ymin)-1).astype('float32')
def inv(y): return (np.asarray(y).reshape(-1,1)+1)*(ymax-ymin)/2+ymin
def metrics(y,p):
    e=np.asarray(p).ravel()-np.asarray(y).ravel()
    return {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e**2))),'max_abs':float(np.abs(e).max())}
def predict(model,x):
    with torch.no_grad(): return inv(keras.ops.convert_to_numpy(model(sx(x),training=False)))
def build(hidden,seed):
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    layers=[keras.layers.Input((4,)),keras.layers.Activation('tanh')]
    if hidden: layers.append(keras.layers.Dense(hidden,activation='tanh'))
    layers.append(keras.layers.Dense(1,activation='linear'))
    model=keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01),loss='mean_squared_error',jit_compile=False)
    return model

SEEDS=list(range(10)); EPOCHS=1000; CHECK=10
summaries=[]; best_by_arch={}; selected=None
for hidden in [0,1,2]:
    arch='4–1' if hidden==0 else f'4–{hidden}–1'
    arch_best=None
    for seed in SEEDS:
        model=build(hidden,seed); history=[]; best=None; best_weights=None
        for epoch in range(1,EPOCHS+1):
            # Один шаг обучения на всех 17 примерах: вычисляем ошибку и обновляем веса.
            model.train_on_batch(sx(Xo),sy(yo))
            if epoch%CHECK==0:
                po=predict(model,Xo); pv=predict(model,Xv)
                mO=metrics(yo,po); mV=metrics(yv,pv)
                history.append({'epoch':epoch,'O_mae':mO['mae'],'V_mae':mV['mae'],
                                'O_mse':mO['rmse']**2,'V_mse':mV['rmse']**2})
                # Сохраняем веса по ошибке на V; данные T в выборе не участвуют.
                if best is None or mV['mae']<best['V']['mae']:
                    best={'architecture':arch,'hidden':hidden,'seed':seed,'epoch':epoch,'O':mO,'V':mV}
                    best_weights=[a.copy() for a in model.get_weights()]
        summaries.append(best)
        item={'summary':best,'weights':best_weights,'history':history}
        if arch_best is None or best['V']['mae']<arch_best['summary']['V']['mae']: arch_best=item
    best_by_arch[arch]=arch_best
    if selected is None or arch_best['summary']['V']['mae']<selected['summary']['V']['mae']: selected=arch_best
    print('FROZEN',json.dumps(arch_best['summary'],ensure_ascii=False),flush=True)

# No T values have been loaded or used above this line.
Xt,yt=load('T'); assert len(Xt)==5
models={}; prediction_rows=[]
names=['Махонин','Айтакова','Постников','Шитов','Караваева']
for arch,item in best_by_arch.items():
    m=build(item['summary']['hidden'],item['summary']['seed']);m.set_weights(item['weights'])
    item['summary']['T']=metrics(yt,predict(m,Xt)); models[arch]=m
    for i,p in enumerate(predict(m,Xt).ravel()):
        prediction_rows.append({'architecture':arch,'candidate':names[i],'actual':float(yt[i,0]),'prediction':float(p),'abs_error':abs(float(yt[i,0])-float(p))})
sm=selected['summary']; model=models[sm['architecture']]
inference_model=keras.models.clone_model(model)
inference_model.set_weights(model.get_weights())
inference_model.save(R/'models/selected_model.keras')
weights=[a.tolist() for a in model.get_weights()]
config={'features':['age','regional_head','previous_perm_campaigns','election_month'],
        'x_min':xmin.tolist(),'x_max':xmax.tolist(),'y_min':ymin,'y_max':ymax,
        'input_activation':'tanh','hidden_activation':'tanh','output_activation':'linear',
        'selected':sm,'weights':weights}
(R/'models/weights_and_scaling.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
def numpy_predict(x):
    z=np.tanh(sx(x))
    w=model.get_weights()
    if sm['hidden']: z=np.tanh(z@w[0]+w[1]); w=w[2:]
    return inv(z@w[0]+w[1])
assert np.allclose(numpy_predict(Xt),predict(model,Xt),atol=2e-5)

# Значимость: смотрим, насколько растёт MAE после перемешивания одного признака.
pi=[]
for split,x,y in [('O',Xo,yo),('V',Xv,yv)]:
    base=metrics(y,numpy_predict(x))['mae']
    rng=np.random.default_rng(20261201)
    perms=list(itertools.permutations(range(4))) if split=='V' else [rng.permutation(len(x)) for _ in range(200)]
    for j in range(4):
        deltas=[]
        for perm in perms:
            xp=x.copy();xp[:,j]=xp[list(perm),j]
            deltas.append(metrics(y,numpy_predict(xp))['mae']-base)
        pi.append({'split':split,'feature':config['features'][j],'delta_mae':float(np.mean(deltas)),
                   'sd_permutations':float(np.std(deltas)),'permutations':len(perms)})
assert next(p['delta_mae'] for p in pi if p['split']=='V' and p['feature']=='election_month')==0
# Для сценариев меняем возраст и статус, фиксируя месяц 9 и прошлые участия 0.
frozen=[]
for head in [0,1]:
    for age in range(35,66):
        p=float(numpy_predict(np.array([[age,head,0,9]],dtype='float32'))[0,0])
        frozen.append({'age':age,'regional_head':head,'previous_perm_campaigns':0,'election_month':9,'prediction':p})
def writecsv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
writecsv('predictions_T.csv',prediction_rows);writecsv('permutation_importance.csv',pi);writecsv('frozen_scenarios.csv',frozen)
writecsv('selected_learning.csv',selected['history'])
report={'selected':sm,'architecture_best':[v['summary'] for v in best_by_arch.values()],
        'all_runs':summaries,'importance':pi,'versions':{'python':platform.python_version(),'keras':keras.__version__,'torch':torch.__version__,'numpy':np.__version__},
        'protocol':{'seeds':SEEDS,'max_epochs':EPOCHS,'checkpoint_every':CHECK,'optimizer':'Adam','learning_rate':0.01,'loss':'MSE of O-scaled targets','batch_size':17,'shuffle':False,'selection':'lowest V MAE across architectures, seeds and checkpoints; T loaded only afterward','input_scaling':'O min-max to [-1,1], followed by tanh; no clipping','output_scaling':'O min-max to [-1,1], inverse transform for reported errors','test_limitation':'T had been inspected in earlier NeuroSimulator experiments; not an untouched prospective test'},
        'data_sha256':{s:hashlib.sha256((DATA/f'{s}_4_inputs.csv').read_bytes()).hexdigest() for s in ['O','V','T']}}
(OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('SELECTED',json.dumps(sm,ensure_ascii=False),flush=True)
print('IMPORTANCE',json.dumps(pi,ensure_ascii=False),flush=True)
