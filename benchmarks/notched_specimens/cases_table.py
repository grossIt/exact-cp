"""Table of the selected cases (results.tex, Table of cases) from the summaries.
usage: python cases_table.py   -> results/cases_summary.csv"""
import json
from common import res

ROWS = [('A1', 'A1'), ('A3', 'A3'), ('B1', 'B1'), ('B3', 'B3'), ('FA', 'A1'), ('FB', 'B1')]   # (case, history)
out = ['case,criterion,coef,history,fexact,fscan,fsean,ereg,eloc,angle']
for tag, hist in ROWS:
    s = json.load(open(res(f'summary_{tag}.json')))
    fs = s.get('criterion', 'FS') == 'FS'
    sc, fmt = (1e3, '%.4f') if fs else (1.0, '%.2f')        # FS in 1e-3, Findley in MPa
    out.append(','.join([tag, 'FS' if fs else 'Findley', '%g' % (s['k'] if fs else s['kF']), hist,
                         fmt % (s['f_exact_reg']*sc), fmt % (s['f_scan_crit']*sc), fmt % (s['f_sean_reg']*sc),
                         '%.2f' % (100*s['e_reg']), '%.2f' % (100*s['e_loc']), '%.1f' % s['angle_exact_sean_deg']]))
open(res('cases_summary.csv'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
