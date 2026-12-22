"""Regional analysis of one Findley case (type B), with the data of its figures.
usage: python analyze_case_g.py <geo> <study or screening json> <h> <tag> [kF]   -> results/*_<tag>.*
The region is processed up to 1500 nodes; certify_F.py completes the certification."""
import sys, json
import numpy as np
from exact_cp.reference import grid_maximum
from common import MAT, load, history, ranges, findley_upper_bound, sph, to_angles, res
from cp_exact import exact, criterion
from seancp_table1 import seancp_many, anchors, family_bases
from evaluate import evaluate

geo, src, h, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
mat = dict(MAT)
if len(sys.argv) > 5: mat['kF'] = float(sys.argv[5])
name = 'Findley'; D = load(geo); xyz = D['xyz']
coef = np.array([r for r in json.load(open(src)) if r['h'] == h][0]['coef'])
q, psi, sig, eps = history(D, coef)
a, b, de, ds = ranges(sig, eps)
ub = findley_upper_bound(ds, sig, mat['kF']); order = np.argsort(ub)[::-1]
n = len(ub); fe = np.full(n, np.nan); fsn = np.full(n, np.nan); nE = np.zeros((n, 3)); nS = np.zeros((n, 3)); done = 0
while True:
    sel = order[done:done+100]
    r = exact(name, de[sel], ds[sel], sig[sel], mat); fe[sel], nE[sel] = r['damage'], r['normal']
    fsn[sel], _, nS[sel], _ = seancp_many(name, de[sel], ds[sel], sig[sel], eps[sel], mat)
    done += len(sel)
    if done >= n or ub[order[done]] < np.nanmax(fsn) or done >= 1500: break
certified = bool(done >= n or ub[order[done]] < np.nanmax(fsn))
proc = order[:done]; ie, isn = int(np.nanargmax(fe)), int(np.nanargmax(fsn)); one = slice(ie, ie+1)
fref, _, nref = grid_maximum(criterion(name, mat), sig[ie], ds[ie])
ang = lambda u, v: float(np.degrees(np.arccos(min(1.0, abs(u @ v)))))
summ = dict(tag=tag, geo=geo, h=h, criterion=name, kF=mat['kF'], n_processed=int(done), certified=certified,
            f_exact_reg=float(fe[ie]), f_sean_reg=float(fsn[isn]), e_reg=float(1-fsn[isn]/fe[ie]),
            elem_crit=int(D['elem'][ie]), elem_crit_sean=int(D['elem'][isn]), f_scan_crit=float(fref),
            rel_exact_scan=float(fe[ie]/fref-1), angle_exact_scan_deg=ang(nE[ie], nref),
            f_sean_crit=float(fsn[ie]), e_loc=float(1-fsn[ie]/fe[ie]), angle_exact_sean_deg=ang(nE[ie], nS[ie]),
            coef=coef.tolist(), a=int(a[ie]), b=int(b[ie]))
json.dump(summ, open(res(f'summary_{tag}.json'), 'w'), indent=1)
print(tag, {k: summ[k] for k in ['n_processed', 'certified', 'f_exact_reg', 'e_reg', 'e_loc', 'rel_exact_scan',
                                 'angle_exact_scan_deg', 'angle_exact_sean_deg']})
np.savetxt(res(f'history_{tag}.csv'), np.c_[psi/(2*np.pi), q], delimiter=',', header='cycle,p_MPa,F_kN,T_Nm',
           comments='', fmt='%.6g')
np.savetxt(res(f'region_{tag}.csv'), np.c_[D['elem'][proc], xyz[proc], fe[proc], fsn[proc], 100*(1-fsn[proc]/fe[proc])],
           delimiter=',', header='elem,x,y,z,f_exact,f_sean,e_loc', comments='', fmt='%.6g')
th = np.arange(0, 90.01, 3.0); ph = np.arange(0, 360.01, 4.0); TH, PH = np.meshgrid(th, ph, indexing='ij')
fm = evaluate(name, sph(np.radians(TH.ravel()), np.radians(PH.ravel()))[None], de[one], ds[one], sig[one], mat)[0]
np.savetxt(res(f'map_{tag}.csv'), np.c_[PH.ravel(), TH.ravel(), fm], delimiter=',', header='phi,theta,f', comments='',
           fmt='%.5g')
v0, v1 = zip(*(family_bases(T) for T in anchors(sig[one], eps[one])))
for j in range(3):
    bb = np.linspace(0, 2*np.pi, 481); t_, p_ = to_angles(np.outer(np.cos(bb), v0[j][0]) + np.outer(np.sin(bb), v1[j][0]))
    rows = []
    for i in range(len(bb)):
        if i and (abs(p_[i]-p_[i-1]) > 20 or abs(t_[i]-t_[i-1]) > 20): rows.append((np.nan, np.nan))
        rows.append((p_[i], t_[i]))
    np.savetxt(res(f'path{j+1}_{tag}.csv'), np.array(rows), delimiter=',', header='phi,theta', comments='', fmt='%.4f')
te, pe = to_angles(nE[ie][None]); ts, ps_ = to_angles(nS[ie][None])
np.savetxt(res(f'max_{tag}.csv'), np.array([[pe[0], te[0], fe[ie]], [ps_[0], ts[0], fsn[ie]]]), delimiter=',',
           header='phi,theta,f', comments='', fmt='%.6g')
