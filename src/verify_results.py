"""Independent float64 forward pass from exported weights and Keras reload check."""
from pathlib import Path
import os,sys,json,csv
R=Path(__file__).resolve().parents[1]
if (R/'packages').exists():sys.path.insert(0,str(R/'packages'))
os.environ['KERAS_BACKEND']='torch';os.environ['KERAS_TORCH_DEVICE']='cpu'
os.environ['KERAS_HOME']=str(R/'.keras')
import numpy as np
import keras
config=json.loads((R/'models/weights_and_scaling.json').read_text(encoding='utf-8'))
report=json.loads((R/'results/report.json').read_text(encoding='utf-8'))
DATA=R/'data'
a=np.loadtxt(DATA/'T_4_inputs.csv',delimiter=',',skiprows=1)
lo=np.array(config['x_min']); hi=np.array(config['x_max'])
x=(2*(a[:,:4]-lo)/(hi-lo)-1)
# Восстанавливаем прогноз из JSON-весов, без обучения и вызова Keras-модели.
z=np.tanh(x);w=[np.array(t) for t in config['weights']]
if config['selected']['hidden']:z=np.tanh(z@w[0]+w[1]);w=w[2:]
p=(z@w[0]+w[1]+1)*(config['y_max']-config['y_min'])/2+config['y_min']
model=keras.models.load_model(R/'models/selected_model.keras',compile=False)
pk=(keras.ops.convert_to_numpy(model(x.astype('float32'),training=False))+1)*(config['y_max']-config['y_min'])/2+config['y_min']
# Прогноз из JSON должен совпасть с сохранённой моделью и таблицей результатов.
assert np.allclose(p,pk,atol=5e-5), (p,pk)
rows=list(csv.DictReader((R/'results/predictions_T.csv').open(encoding='utf-8-sig')))
rows=[r for r in rows if r['architecture']==config['selected']['architecture']]
assert np.allclose(pk.ravel(),[float(r['prediction']) for r in rows],atol=5e-5)
err=p.ravel()-a[:,4]
assert abs(np.abs(err).mean()-report['selected']['T']['mae'])<5e-5
assert abs(np.sqrt((err**2).mean())-report['selected']['T']['rmse'])<5e-5
learning=list(csv.DictReader((R/'results/selected_learning.csv').open(encoding='utf-8-sig')))
assert int(min(learning,key=lambda r:float(r['V_mae']))['epoch'])==report['selected']['epoch']
assert model.count_params()==13
print('PASS: exported weights, saved Keras model, predictions, MAE/RMSE, V checkpoint, 13 parameters')
