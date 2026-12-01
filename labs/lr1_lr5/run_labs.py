"""Расчётная реализация лабораторных №1 и №5. Запуск: python run_labs.py."""
from pathlib import Path
import csv, json, math, random, hashlib
R = Path(__file__).resolve().parent
X = [(0, 0), (0, 1), (1, 0), (1, 1)]
D = [0, 1, 1, 0]

def step(s, theta):
    return int(s >= theta)

def save_csv(name, rows):
    with (R / 'results' / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def sigmoid(s):
    if s >= 0:
        return 1 / (1 + math.exp(-s))
    e = math.exp(s)
    return e / (1 + e)

def forward(p, x):
    h = [sigmoid(p[j * 3] * x[0] + p[j * 3 + 1] * x[1] + p[j * 3 + 2]) for j in range(2)]
    y = sigmoid(p[6] * h[0] + p[7] * h[1] + p[8])
    return (h, y)

def mse(p):
    return sum(((d - forward(p, x)[1]) ** 2 for x, d in zip(X, D))) / 4

def direction(p, x, d):
    h, y = forward(p, x)
    out = y * (1 - y) * (d - y)
    hidden = [h[j] * (1 - h[j]) * p[6 + j] * out for j in range(2)]
    return [hidden[0] * x[0], hidden[0] * x[1], hidden[0], hidden[1] * x[0], hidden[1] * x[1], hidden[1], out * h[0], out * h[1], out]

def initial(seed):
    rng = random.Random(seed)
    return [rng.uniform(-1, 1) for _ in range(9)]

def main():
    (R / 'results').mkdir(exist_ok=True)
    logic = []
    for name, weights, theta, target in [('AND', (1, 1), 2, [0, 0, 0, 1]), ('OR', (1, 1), 1, [0, 1, 1, 1]), ('NOT', (-1, 0), 0, [1, 1, 0, 0])]:
        for (x1, x2), expected in zip(X, target):
            s = weights[0] * x1 + weights[1] * x2
            y = step(s, theta)
            assert y == expected
            logic.append(dict(function=name, x1=x1, x2=x2, w1=weights[0], w2=weights[1], theta=theta, S=s, expected=expected, y=y))
    save_csv('lab1_logic.csv', logic)
    search = []
    for w1 in range(-3, 4):
        for w2 in range(-3, 4):
            for theta in range(-4, 5):
                pred = [step(w1 * x1 + w2 * x2, theta) for x1, x2 in X]
                search.append(dict(w1=w1, w2=w2, theta=theta, outputs=' '.join(map(str, pred)), correct=sum((a == b for a, b in zip(pred, D)))))
    assert len(search) == 441 and max((r['correct'] for r in search)) == 3
    save_csv('lab1_xor_search.csv', search)
    manual = []
    for (x1, x2), d in zip(X, D):
        s1 = 0.5 * x1 - 0.5 * x2
        s2 = -0.5 * x1 + 0.5 * x2
        h1 = step(s1, 0.5)
        h2 = step(s2, 0.5)
        s3 = h1 + h2
        y = step(s3, 0.5)
        assert y == d
        manual.append(dict(x1=x1, x2=x2, S1=s1, S2=s2, h1=h1, h2=h2, S3=s3, y=y, d=d))
    save_csv('lab5_manual_xor.csv', manual)
    p0 = initial(7)
    grad_error = 0
    for x, d in zip(X, D):
        g = direction(p0, x, d)
        for j in range(9):
            plus = p0[:]
            minus = p0[:]
            plus[j] += 1e-06
            minus[j] -= 1e-06
            numerical = ((d - forward(plus, x)[1]) ** 2 / 2 - (d - forward(minus, x)[1]) ** 2 / 2) / 2e-06
            grad_error = max(grad_error, abs(g[j] + numerical))
    assert grad_error < 1e-08
    history = []
    runs = []
    weights = {}
    for seed in [0, 7]:
        for eta in [0.1, 0.5, 1.0]:
            p = initial(seed)
            history.append(dict(seed=seed, eta=eta, epoch=0, mse=mse(p)))
            snapshots = {}
            for epoch in range(1, 100001):
                for x, d in zip(X, D):
                    delta = direction(p, x, d)
                    p = [w + eta * g for w, g in zip(p, delta)]
                error = mse(p)
                if epoch in [400, 1000]:
                    snapshots[str(epoch)] = error
                if epoch == 1 or epoch % 50 == 0 or error <= 0.001:
                    history.append(dict(seed=seed, eta=eta, epoch=epoch, mse=error))
                if error <= 0.001:
                    break
            pred = [forward(p, x)[1] for x in X]
            labels = [int(y >= 0.5) for y in pred]
            weights[f'{seed}_{eta}'] = p
            runs.append(dict(eta=eta, seed=seed, converged=error <= 0.001, epochs=epoch, mse=error, max_abs_error=max((abs(d - y) for d, y in zip(D, pred))), correct=sum((a == b for a, b in zip(D, labels))), mse_epoch_400=snapshots.get('400'), mse_epoch_1000=snapshots.get('1000')))
    save_csv('lab5_training_runs.csv', runs)
    save_csv('lab5_learning.csv', history)
    pred = []
    for run in runs:
        eta = str(run['eta'])
        seed = run['seed']
        p = weights[f'{seed}_{eta}']
        for x, d in zip(X, D):
            h, y = forward(p, x)
            pred.append(dict(seed=seed, eta=eta, x1=x[0], x2=x[1], h1=h[0], h2=h[1], d=d, y=y, label=int(y >= 0.5), abs_error=abs(d - y)))
    save_csv('lab5_predictions.csv', pred)
    (R / 'results' / 'weights.json').write_text(json.dumps(weights, indent=2) + '\n', encoding='utf-8')
    summary = dict(lab1_truth_tables_pass=True, xor_search_configurations=len(search), xor_search_best_correct=3, manual_xor_correct=4, seeds=[0, 7], initialization='uniform[-1,1]', order=X, activation='logistic sigmoid, all three neurons', architecture='2-2-1 (two computational layers, nine learned parameters)', loss='mean squared error over all four truth-table rows; online updates use gradient of half squared error per row', stop_mse=0.001, max_epochs=100000, gradient_check_max_abs_difference=grad_error, runs=runs, implementation='Python standard library; native GUI observations are recorded separately')
    (R / 'results' / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
