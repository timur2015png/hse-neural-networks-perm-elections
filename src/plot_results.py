"""Rebuild publication figures from manually transcribed NeuroSimulator outputs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    with (ROOT/'results'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
t=read('test_2025.csv');s=read('scenarios.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.8))
x=list(range(len(t)));w=.36
a.bar([v-w/2 for v in x],[float(r['actual_percent']) for r in t],w,label='Факт',color='#215a77')
a.bar([v+w/2 for v in x],[float(r['predicted_percent']) for r in t],w,label='Прогноз',color='#d87732')
a.set_xticks(x,[r['candidate'].split()[0] for r in t],rotation=45,ha='right');a.set_ylabel('Доля голосов, %');a.set_ylim(0,85);a.set_title('а) Проверка на кампании 2025 года',fontsize=12);a.legend(fontsize=10)
ages=[int(r['age']) for r in s]
b.plot(ages,[float(r['prediction_head_0']) for r in s],'-o',label='X2 = 0',color='#215a77')
b.plot(ages,[float(r['prediction_head_1']) for r in s],'-o',label='X2 = 1',color='#d87732')
b.set_xlabel('Возраст, лет');b.set_ylabel('Прогноз доли голосов, %');b.set_xlim(33,67);b.set_ylim(0,85);b.set_xticks(ages);b.set_title('б) Замораживание при X3 = 0',fontsize=12);b.legend(fontsize=10)
for ax in [a,b]:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout(pad=.8);fig.savefig(ROOT/'figures'/'test_and_scenarios.png',dpi=240);plt.close(fig)
print('FIGURE_CREATED')
