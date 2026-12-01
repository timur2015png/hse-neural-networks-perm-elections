from pathlib import Path
import csv,json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
(R/'figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
X=[(0,0),(0,1),(1,0),(1,1)]
fig,axes=plt.subplots(1,3,figsize=(10,3.6))
for ax,name,target,threshold in zip(axes,['AND','OR','XOR'],[[0,0,0,1],[0,1,1,1],[0,1,1,0]],[2,1,None]):
 for (x1,x2),d in zip(X,target):
  ax.scatter(x1,x2,s=100,color=['#286080','#df7a25'][d],zorder=3);ax.annotate(str(d),(x1,x2),xytext=(6,6),textcoords='offset points')
 if threshold is not None:
  ax.plot([-.2,1.2],[threshold+.2,threshold-1.2],color='gray',label='S = θ')
 ax.set(xlim=(-.2,1.2),ylim=(-.2,1.2),xlabel='X1',ylabel='X2',title=name,xticks=[0,1],yticks=[0,1]);ax.grid(alpha=.25);ax.set_aspect('equal')
fig.tight_layout();fig.savefig(R/'figures/lab1_logic.png',dpi=180);plt.close(fig)
with (R/'results/lab5_learning.csv').open(encoding='utf-8-sig') as f:learning=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(9,3.7),sharey=True)
for ax,seed in zip(axes,[0,7]):
 for eta in [.1,.5,1.]:
  vals=[v for v in learning if int(v['seed'])==seed and float(v['eta'])==eta and int(v['epoch'])>0]
  ax.plot([int(v['epoch']) for v in vals],[float(v['mse']) for v in vals],label=f'η = {eta:g}')
 ax.axhline(.001,color='gray',ls='--',label='Порог MSE = 0,001');ax.set(xscale='log',yscale='log',xlabel='Эпоха',title=f'Seed {seed}');ax.grid(alpha=.25);ax.legend(fontsize=9)
axes[0].set_ylabel('MSE по четырём строкам XOR')
fig.tight_layout();fig.savefig(R/'figures/lab5_learning.png',dpi=180);plt.close(fig)
from run_labs import forward
w=json.loads((R/'results/weights.json').read_text())['0_0.5']
import numpy as np
z=np.linspace(-.1,1.1,150);a,b=np.meshgrid(z,z);pred=np.array([[forward(w,(xx,yy))[1] for xx in z] for yy in z])
fig,ax=plt.subplots(figsize=(5.5,4.5))
im=ax.contourf(a,b,pred,levels=np.linspace(0,1,21),cmap='RdBu_r',vmin=0,vmax=1)
ax.contour(a,b,pred,levels=[.5],colors='black',linewidths=1.1)
for x,d in zip(X,[0,1,1,0]):
 ax.scatter(*x,color=['#286080','#df7a25'][d],edgecolor='white',s=95);ax.annotate(f'd={d}',x,xytext=(6,7),textcoords='offset points')
ax.set(xlabel='X1',ylabel='X2',title='Обученная сеть 2–2–1: seed 0, η = 0,5',aspect='equal');fig.colorbar(im,ax=ax,label='Непрерывный выход y')
fig.tight_layout();fig.savefig(R/'figures/lab5_xor_surface.png',dpi=180);plt.close(fig)
print('Saved three figures')
