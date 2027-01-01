"""Reproduces the all-submission pass rates and the random-answer baseline
from the shared files. Run next to a CS-IF checkout (folder name CS-IF)."""
import csv, sys
import numpy as np
sys.path[:0] = ['.', 'CS-IF']
import run_study as S

counts = {r['id']: r for r in csv.DictReader(open('rating_counts.csv', encoding='utf-8'))}
ids = list(counts)
c = np.array([[int(counts[i][k]) for k in ('english', 'hindi', 'hinglish', 'any')] for i in ids])
n = c.sum(1)

def rates(path):
    d = {}
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        ok = all(S.check_constraint(k, [(1, r['reply'])])[0] is not False for k in S.DATA[r['id']]['constraints'])
        en = bool(S.check_output_language(r['reply'], 'en')[0])
        d.setdefault(r['id'], []).append((ok and en, ok and not en))
    return np.array([np.mean(d[i], 0) for i in ids]).T   # average the 3 replies per prompt

pe, po = rates('replies.csv')
E, N = (c[:, 0] + c[:, 3]) / n, 1 - c[:, 0] / n
rng = np.random.default_rng(0)
R = np.array([rng.multinomial(m, [.25] * 4, size=20000) for m in n]).transpose(1, 0, 2)
RE, RN = (R[..., 0] + R[..., 3]) / n, 1 - R[..., 0] / n
print('English required', round(100 * pe.mean(), 1))
for t in (.3, .5, .7, .9):
    obs = (pe * (E >= t - 1e-9) + po * (N >= t - 1e-9)).mean()
    ran = (pe * (RE >= t - 1e-9) + po * (RN >= t - 1e-9)).mean()
    print(f'threshold {t}: observed {100*obs:.1f}  random {100*ran:.1f}')
print('weighted: observed', round(100 * (pe * E + po * N).mean(), 1), ' random', round(100 * (pe * .5 + po * .75).mean(), 1))
