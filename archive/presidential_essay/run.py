import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from data import *
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
ACT = {"Медведев":70.28,"Зюганов":17.72,"Жириновский":9.35,"Богданов":1.30}  # ЦИК 2008, сверить

ru = pd.DataFrame(RU, columns=["year","name"]+RU_COLS+["d"])
te = pd.DataFrame(RU_TEST, columns=["year","name"]+RU_COLS+["d"]); te["d"]=te.name.map(ACT)
print("RU train", len(ru), ru.groupby("year").size().to_dict())
for c in ["sex","post","marital","fame","party"]: print(c, ru[c].value_counts().sort_index().to_dict())

def mlp(seed): return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(6,), alpha=1e-3, max_iter=20000, random_state=seed))
class Ens:
    def __init__(s, n=20): s.n=n
    def fit(s,X,y): s.m=[mlp(i).fit(X,y) for i in range(s.n)]; return s
    def predict(s,X): return np.mean([m.predict(X) for m in s.m],0)
    def all(s,X): return np.array([m.predict(X) for m in s.m])
class Mean:
    def fit(s,X,y): s.v=y.mean(); return s
    def predict(s,X): return np.full(len(X), s.v)
class Rule:  # среднее по группе (должность>0, известность)
    def fit(s,X,y):
        s.t=pd.DataFrame({"k":list(zip(X[:,5]>0,X[:,9])),"y":y}).groupby("k").y.mean(); s.g=y.mean(); return s
    def predict(s,X): return np.array([s.t.get((a>0,b), s.g) for a,b in zip(X[:,5],X[:,9])])
models = {"Среднее":Mean, "Правило должность+известность":Rule,
 "Ridge":lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
 "1-NN":lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=1)),
 "Random Forest":lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0),
 "MLP (ансамбль 20)":Ens}
X, y = ru[RU_COLS].values.astype(float), ru.d.values
rows=[]
for name, M in models.items():
    errs=[]; wins=0
    for yr in ru.year.unique():
        tr, ts = ru.year!=yr, ru.year==yr
        p = M().fit(X[tr], y[tr]).predict(X[ts]); errs += list(np.abs(p-y[ts]))
        wins += ru[ts].name.values[p.argmax()] == ru[ts].name.values[y[ts].argmax()]
    m = M().fit(X, y); p8 = m.predict(te[RU_COLS].values.astype(float))
    rows.append([name, np.mean(errs), f"{wins}/4", np.mean(np.abs(p8-te.d)), np.abs(p8-te.d).max(), te.name[p8.argmax()]]
                + list(np.round(p8,1)))
res = pd.DataFrame(rows, columns=["модель","MAE LOEO","победитель LOEO","MAE 2008","max err 2008","победитель 2008"]+list(te.name))
pd.set_option("display.width",250); print(res.round(2).to_string())

# ближайший сосед Медведева
sc = StandardScaler().fit(X); dist = np.linalg.norm(sc.transform(X)-sc.transform(te[RU_COLS].values[[3]].astype(float)),axis=1)
print("\nближайшие к Медведеву:", ru.assign(dist=dist).nsmallest(3,"dist")[["year","name","d","dist"]].to_string())

# кривые по возрасту
ens = Ens(20).fit(X,y)
for nm in ["Медведев","Жириновский"]:
    base = te[te.name==nm][RU_COLS].values.astype(float)
    ages=np.array([45,55,65,70,80]); G=np.repeat(base,len(ages),0); G[:,1]=ages
    A=ens.all(G); print(f"\n{nm} возраст {ages.tolist()}\n среднее {A.mean(0).round(1).tolist()}\n min {A.min(0).round(1).tolist()}\n max {A.max(0).round(1).tolist()}")
print("максимальный возраст в обучении:", ru.age.max(), "; кандидаты 60+:", ru[ru.age>=60][["year","name","age","d"]].values.tolist())

# Хакамада: развод
hk = ru[ru.name=="Хакамада"][RU_COLS].values.astype(float); hd = hk.copy(); hd[0,7]=2
A=ens.all(np.vstack([hk,hd])); print("\nХакамада исход/развод: среднее", A.mean(0).round(1), "разброс по сидам", A.min(0).round(1), A.max(0).round(1))

# США/Франция
uf = pd.DataFrame(US_FR, columns=["name","age","orig","mar","kids","act","d"]); ut = pd.DataFrame(US_FR_TEST, columns=uf.columns)
Xu, yu, Xt, yt = uf.iloc[:,1:6].values.astype(float), uf.d.values, ut.iloc[:,1:6].values.astype(float), ut.d.values
print("\nUS/FR train", len(uf), "побед", yu.sum(), "; test побед", yt.sum())
def clf(seed): return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(5,), alpha=1e-3, max_iter=20000, random_state=seed))
for nm, f in {"мажоритарный":None, "логрег":lambda s: make_pipeline(StandardScaler(), LogisticRegression()), "MLP":clf}.items():
    if f is None: loo = (yu==1).mean(); tst=(yt==1).mean()
    else:
        loo = np.mean([np.mean([f(s).fit(np.delete(Xu,i,0),np.delete(yu,i)).predict(Xu[[i]])[0]==yu[i] for i in range(len(yu))]) for s in range(5)])
        tst = np.mean([np.mean(f(s).fit(Xu,yu).predict(Xt)==yt) for s in range(10)])
    print(f"{nm}: LOO acc {loo:.2f}, test acc {tst:.2f}")
rng=np.random.default_rng(0); hits=0; N=500
for k in range(N):
    hits += np.all(clf(k%5).fit(Xu, rng.permutation(yu)).predict(Xt)==yt)
print(f"перестановочный тест: 5/5 на тесте при перемешанных метках в {hits}/{N} = {hits/N:.2f}")
