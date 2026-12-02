from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    with (ROOT/'results'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
s=json.loads((ROOT/'results'/'python_summary.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
def finish(fig,name):
    fig.tight_layout();fig.savefig(ROOT/'figures'/name,dpi=210,bbox_inches='tight');plt.close(fig)
h=[r for r in read('python_learning_curves.csv') if r['architecture']=='3-1-1' and int(r['seed'])==s['selected_seed']]
fig,ax=plt.subplots(figsize=(8,4))
for k,label,col in [('O_mae','Обучение O','#b64536'),('V_mae','Валидация V','#245c92')]:ax.plot([int(r['epoch']) for r in h],[float(r[k]) for r in h],label=label,color=col)
ax.axvline(s['selected_epoch'],color='gray',ls='--',label=f"Выбрано: {s['selected_epoch']} эпох")
ax.set(xlabel='Число эпох',ylabel='MAE, процентные пункты');ax.grid(alpha=.2);ax.legend();finish(fig,'python_learning.png')
p=[r for r in read('python_predictions.csv') if r['model']=='Python 3-1-1' and r['split']=='T']
with (ROOT/'data'/'neurosimulator_test_2025.csv').open(encoding='utf-8-sig') as f:ns=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(8,4.3));x=np.arange(len(p));w=.25
for delta,values,label,col in [(-w,[float(r['actual']) for r in p],'Факт','#4c4c4c'),(0,[float(r['predicted_percent']) for r in ns],'Нейросимулятор','#d5782e'),(w,[float(r['prediction']) for r in p],'Python','#245c92')]:ax.bar(x+delta,values,w,label=label,color=col)
ax.set_xticks(x,[r['name'].split()[0] for r in p]);ax.set_ylabel('Доля голосов, %');ax.set_ylim(0,90);ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);finish(fig,'implementation_comparison.png')
imp=read('permutation_importance.csv');names=['Возраст','Губернатор / врио','Прошлые участия'];keys=['age','regional_head','previous_perm_campaigns']
fig,axes=plt.subplots(1,2,figsize=(9.5,4))
for ax,split,title in zip(axes,['O','V'],['O: 100 перестановок','V: все 24 перестановки']):
    vals=[float(next(r['mean_delta_mae'] for r in imp if r['split']==split and r['feature']==k)) for k in keys]
    ax.barh(names,vals,color=['#5384a4','#d5782e','#5384a4']);ax.axvline(0,color='black',lw=.7);ax.set_xlabel('Средний прирост MAE, п. п.');ax.set_title(title)
    for i,val in enumerate(vals):ax.text(val,i,f' {val:.2f}',va='center',ha='left' if val>=0 else 'right',fontsize=10)
    ax.margins(x=.2)
finish(fig,'permutation_importance.png')
sc=read('scenarios_comparison.csv');seeds=read('scenarios_seed_stability.csv')
fig,axes=plt.subplots(1,2,figsize=(9.5,4.1))
for ax,head in zip(axes,[0,1]):
    selected=[r for r in sc if int(r['regional_head'])==head];ages=[int(r['age']) for r in selected]
    for seed in range(10):
        a=[r for r in seeds if int(r['seed'])==seed and int(r['regional_head'])==head];ax.plot([int(r['age']) for r in a],[float(r['prediction']) for r in a],color='gray',alpha=.18,lw=.8)
    ax.plot(ages,[float(r['neurosimulator']) for r in selected],'-o',color='#d5782e',label='Нейросимулятор')
    ax.plot(ages,[float(r['python']) for r in selected],'-s',color='#245c92',label='Python, выбранная сеть')
    if head==1:ax.axvspan(35,38,color='gray',alpha=.12);ax.axvspan(60,65,color='gray',alpha=.12)
    ax.set(xlabel='Возраст, лет',ylabel='Прогноз доли голосов, %',title=f'X2 = {head}, X3 = 0');ax.grid(alpha=.2);ax.legend(fontsize=9)
finish(fig,'scenarios_models.png')
print('FOUR_FIGURES_CREATED')
