from pathlib import Path
import sys,json,csv
R=Path(__file__).resolve().parents[1]
if (R/'packages').exists():sys.path.insert(0,str(R/'packages'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
O=R/'results'
report=json.loads((O/'report.json').read_text(encoding='utf-8'))
def read(name):
    with (O/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
# Графики строим по готовым таблицам, модель здесь не обучается.
history=read('selected_learning.csv');pi=read('permutation_importance.csv');frozen=read('frozen_scenarios.csv')
selected=report['selected']['architecture']
pred=[r for r in read('predictions_T.csv') if r['architecture']==selected]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,ax=plt.subplots(1,2,figsize=(10,3.0))
for a,metric,title in zip(ax,['mse','mae'],['а) Средний квадрат ошибки','б) Средняя абсолютная ошибка']):
    for split,label,c in [('O','Обучение O','#c33b35'),('V','Валидация V','#256baf')]:
        a.plot([int(r['epoch']) for r in history],[float(r[f'{split}_{metric}']) for r in history],label=label,color=c,lw=1.4)
    a.axvline(report['selected']['epoch'],color='#555555',ls='--',lw=1,label='Выбранная эпоха')
    a.set(xlabel='Эпоха',ylabel='п. п.²' if metric=='mse' else 'п. п.',title=title)
    a.legend(fontsize=8);a.grid(alpha=.2)
fig.tight_layout();fig.savefig(O/'learning.png',dpi=220);plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(10,6.6))
x=np.arange(5);w=.25
actual=[float(r['actual']) for r in pred];yp=[float(r['prediction']) for r in pred]
# Прогнозы выбранной сети Нейросимулятора перенесены с её экрана проверки.
ns=[57.8514,4.3353,2.1153,12.6337,2.5733]
for dx,v,label,c in [(-w,actual,'Факт','#555555'),(0,ns,'Нейросимулятор 4–1–1','#a6542b'),(w,yp,f'Keras {selected}','#256baf')]:
    axes[0,0].bar(x+dx,v,w,label=label,color=c)
axes[0,0].set_xticks(x,[r['candidate'] for r in pred],rotation=18,ha='right')
axes[0,0].set(title='а) Доли голосов в 2025 году',ylabel='%');axes[0,0].legend(fontsize=7)
axes[0,1].bar(x-w/2,np.array(ns)-actual,w,label='Нейросимулятор',color='#a6542b')
axes[0,1].bar(x+w/2,np.array(yp)-actual,w,label='Keras',color='#256baf')
axes[0,1].axhline(0,color='black',lw=.6)
axes[0,1].set_xticks(x,[r['candidate'] for r in pred],rotation=18,ha='right')
axes[0,1].set(title='б) Отклонения прогноза от факта',ylabel='п. п.');axes[0,1].legend(fontsize=8)
labels=['Возраст','Статус главы','Предыдущие\nучастия','Месяц']; xx=np.arange(4)
for dx,split,c in [(-.18,'O','#a6542b'),(.18,'V','#256baf')]:
    rows=[r for r in pi if r['split']==split]
    axes[1,0].bar(xx+dx,[float(r['delta_mae']) for r in rows],.36,label=split,color=c)
axes[1,0].set_xticks(xx,labels,fontsize=9);axes[1,0].set(title='в) Перестановочная значимость Keras',ylabel='Прирост MAE, п. п.')
axes[1,0].axhline(0,color='black',lw=.6);axes[1,0].legend(fontsize=8)
for head,label,c in [(0,'Без должности главы','#256baf'),(1,'Губернатор или врио','#a6542b')]:
    rows=[r for r in frozen if int(r['regional_head'])==head]
    axes[1,1].plot([int(r['age']) for r in rows],[float(r['prediction']) for r in rows],label=label,color=c)
axes[1,1].set(title='г) Замораживание входов Keras',xlabel='Возраст кандидата, лет',ylabel='Прогноз доли голосов, %')
axes[1,1].legend(fontsize=8);axes[1,1].text(.02,.02,'Месяц = 9; предыдущие участия = 0',transform=axes[1,1].transAxes,fontsize=8)
for a in axes.ravel():a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
fig.tight_layout();fig.savefig(O/'analysis.png',dpi=240);plt.close(fig)
print('PLOTS SAVED')
