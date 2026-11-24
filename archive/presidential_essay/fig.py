import warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from data import *
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
ru = pd.DataFrame(RU, columns=["year","name"]+RU_COLS+["d"]); X=ru[RU_COLS].values.astype(float); y=ru.d.values
ms=[make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(6,), alpha=1e-3, max_iter=20000, random_state=i)).fit(X,y) for i in range(20)]
te = {r[1]: np.array(r[2:12],float) for r in RU_TEST}
# Жириновский 2012 (65 лет, 5-я попытка) и 2018 (71, 6-я)
z12=te["Жириновский"].copy(); z12[1]=65; z12[3]=5
z18=te["Жириновский"].copy(); z18[1]=71; z18[3]=6
P=np.array([m.predict(np.vstack([z12,z18])) for m in ms])
print("Жириновский 2012/2018 прогноз: среднее", P.mean(0).round(1), "min", P.min(0).round(1), "max", P.max(0).round(1), "факт 6.22 / 5.65")
ages=np.arange(40,81)
plt.rcParams.update({"font.family":"Times New Roman","font.size":11})
fig,ax=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
for a,nm in zip(ax,["Медведев","Жириновский"]):
    G=np.repeat(te[nm][None],len(ages),0); G[:,1]=ages
    A=np.array([m.predict(G) for m in ms])
    for c in A: a.plot(ages,c,color="#9aa7b8",lw=.8)
    a.plot(ages,A.mean(0),color="#1f3a5f",lw=2.2,label="среднее 20 сетей")
    a.axvspan(69,80,color="#f0e2c8",alpha=.6,label="старше всех в обучении (69)")
    if nm=="Жириновский": a.scatter([65,71],[6.22,5.65],color="#b5432a",zorder=5,label="факт: 2012 и 2018")
    a.set_title(nm); a.set_xlabel("возраст, лет"); a.grid(alpha=.3); a.set_ylim(-30,120)
ax[0].set_ylabel("прогноз, % голосов"); ax[1].legend(loc="upper left",fontsize=9)
fig.tight_layout(); fig.savefig("age_curves.png",dpi=200)
