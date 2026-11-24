import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from data import *
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
uf = pd.DataFrame(US_FR, columns=["name","age","orig","mar","kids","act","d"])
X, y = uf.iloc[:,1:6].values.astype(float), uf.d.values
R = pd.DataFrame(RU2008_PART1, columns=["name","age","orig","mar","kids","act"]); Xr = R.iloc[:,1:].values.astype(float)
P = np.array([make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(5,), alpha=1e-3, max_iter=20000, random_state=s)).fit(X,y).predict(Xr) for s in range(100)])
first = pd.Series(R.name.values[P.argmax(1)]).value_counts(); last = pd.Series(R.name.values[P.argmin(1)]).value_counts()
print("MLP 100 сидов, кто первый:", first.to_dict()); print("кто последний:", last.to_dict())
print("средний прогноз:", dict(zip(R.name, P.mean(0).round(2))))
lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(X,y)
print("логрег P(win):", dict(zip(R.name, lr.predict_proba(Xr)[:,1].round(2))))
print("коэф. логрег (станд.):", dict(zip(["age","orig","mar","kids","act"], lr[-1].coef_[0].round(2))))
nn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3)).fit(X,y)
print("3-NN:", dict(zip(R.name, nn.predict(Xr).round(2))))
# Медведев с возрастом Иванова
m = Xr[[1]].copy(); m[0,0] = 55
Pm = np.array([make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(5,), alpha=1e-3, max_iter=20000, random_state=s)).fit(X,y).predict(m)[0] for s in range(100)])
print("Медведев 42 -> 55 лет: средний прогноз", P[:,1].mean().round(2), "->", Pm.mean().round(2))
print("младше 50 в обучении:", uf[uf.age<50][["name","age","d"]].values.tolist())
