"""Regional analysis of one selected FS case, with the data of its figures.
usage: python analyze_case.py <geo> <screening json> <h> <k> <tag>   -> results/{summary,history,region,map,path1-3,
       cands,max}_<tag>.*  (cands_<tag>.csv is rewritten by post_cands.py)"""
import sys, json, time
import numpy as np
from exact_cp.reference import grid_maximum
from common import MAT, load, history, ranges, fs_upper_bound, von_mises, sph, to_angles, res
from cp_exact import exact, criterion
from seancp_table1 import seancp_many, anchors, family_bases
from evaluate import evaluate

geo, src, h, k, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
mat = dict(MAT, kFS=k); D = load(geo); xyz = D['xyz']
coef = np.array([r for r in json.load(open(src)) if r['h'] == h][0]['coef'])
q, psi, sig, eps = history(D, coef)
a, b, de, ds = ranges(sig, eps)
ub = fs_upper_bound(de, sig, k); order = np.argsort(ub)[::-1]

# regional maxima, certified: nodes by decreasing upper bound until the bound falls below the SeAn-CP maximum
n = len(ub); fe = np.full(n, np.nan); fsn = np.full(n, np.nan); nE = np.zeros((n, 3)); nS = np.zeros((n, 3))
done = 0; CH = 200; tex = 0.0
while True:
    sel = order[done:done+CH]
    t1 = time.time(); r = exact('FS', de[sel], ds[sel], sig[sel], mat); tex += time.time()-t1
    fe[sel], nE[sel] = r['damage'], r['normal']
    fsn[sel], _, nS[sel], _ = seancp_many('FS', de[sel], ds[sel], sig[sel], eps[sel], mat)
    done += len(sel)
    if done >= n or ub[order[done]] < np.nanmax(fsn) or done >= 3000:
        break
proc = order[:done]
certified = bool(done >= n or ub[order[done]] < np.nanmax(fsn))
ie, isn = int(np.nanargmax(fe)), int(np.nanargmax(fsn))
FE, FS = fe[ie], fsn[isn]
print(tag, 'processed', done, 'nodes, certified:', certified, ' exact time/node %.4f s' % (tex/done))

# critical node: independent reference (0.5 deg grid + Nelder-Mead), candidate set, SeAn-CP circles
one = slice(ie, ie+1); crit = criterion('FS', mat)
t1 = time.time(); fref, _, nref = grid_maximum(crit, sig[ie], de[ie]); tsc = time.time()-t1
t1 = time.time(); rx = exact('FS', de[one], ds[one], sig[one], mat, return_candidates=True); tx1 = time.time()-t1
fx, nx = float(rx['damage'][0]), rx['normal'][0]
Call, fall = rx['candidates'][0], rx['candidate_damage'][0]
fs_loc, per, nsl, same = seancp_many('FS', de[one], ds[one], sig[one], eps[one], mat)
ang = lambda u, v: float(np.degrees(np.arccos(min(1.0, abs(u @ v)))))
summ = dict(tag=tag, geo=geo, h=h, k=k, n_cases=len(q), n_elem=int(n), n_processed=int(done), certified=certified,
            f_exact_reg=float(FE), f_sean_reg=float(FS), e_reg=float(1-FS/FE), elem_crit=int(D['elem'][ie]),
            elem_crit_sean=int(D['elem'][isn]), f_scan_crit=float(fref), f_exact_crit=fx, rel_exact_scan=fx/fref-1,
            angle_exact_scan_deg=ang(nx, nref), f_sean_crit=float(fs_loc[0]), e_loc=1-float(fs_loc[0])/fx,
            per_path=per[0].tolist(), angle_exact_sean_deg=ang(nx, nsl[0]), seancp_same_pair=bool(same[0]),
            n_candidates=int(len(Call)), notes=list(rx['notes'][0]), t_exact_point_s=tx1, t_scan_point_s=tsc,
            coef=coef.tolist(), vm_max=float(von_mises(sig).max()), a=int(a[ie]), b=int(b[ie]))
json.dump(summ, open(res(f'summary_{tag}.json'), 'w'), indent=1)
print(json.dumps({x: summ[x] for x in ['e_reg', 'e_loc', 'rel_exact_scan', 'angle_exact_scan_deg',
                                        'angle_exact_sean_deg', 'n_candidates', 'certified']}))

# data of the figures
np.savetxt(res(f'history_{tag}.csv'), np.c_[psi/(2*np.pi), q], delimiter=',', header='cycle,p_MPa,F_kN,T_Nm',
           comments='', fmt='%.6g')
np.savetxt(res(f'region_{tag}.csv'), np.c_[D['elem'][proc], xyz[proc], fe[proc]*1e3, fsn[proc]*1e3,
                                          100*(1-fsn[proc]/fe[proc])],
           delimiter=',', header='elem,x,y,z,f_exact,f_sean,e_loc', comments='', fmt='%.6g')
th = np.arange(0, 90.01, 3.0); ph = np.arange(0, 360.01, 4.0)            # 31 x 91 grid (TeX memory)
TH, PH = np.meshgrid(th, ph, indexing='ij')
f_map = evaluate('FS', sph(np.radians(TH.ravel()), np.radians(PH.ravel()))[None], de[one], ds[one], sig[one], mat)[0]
np.savetxt(res(f'map_{tag}.csv'), np.c_[PH.ravel(), TH.ravel(), f_map*1e3], delimiter=',', header='phi,theta,f',
           comments='', fmt='%.5g')
v0, v1 = zip(*(family_bases(T) for T in anchors(sig[one], eps[one])))
for j in range(3):                                                         # circles, with a break where they wrap
    bb = np.linspace(0, 2*np.pi, 481); t_, p_ = to_angles(np.outer(np.cos(bb), v0[j][0]) + np.outer(np.sin(bb), v1[j][0]))
    rows = []
    for i in range(len(bb)):
        if i and (abs(p_[i]-p_[i-1]) > 20 or abs(t_[i]-t_[i-1]) > 20):
            rows.append((np.nan, np.nan))
        rows.append((p_[i], t_[i]))
    np.savetxt(res(f'path{j+1}_{tag}.csv'), np.array(rows), delimiter=',', header='phi,theta', comments='', fmt='%.4f')
t_, p_ = to_angles(Call)
np.savetxt(res(f'cands_{tag}.csv'), np.c_[p_, t_, fall*1e3], delimiter=',', header='phi,theta,f', comments='', fmt='%.5g')
te, pe = to_angles(nx[None]); ts, ps_ = to_angles(nsl)
np.savetxt(res(f'max_{tag}.csv'), np.array([[pe[0], te[0], fx*1e3], [ps_[0], ts[0], fs_loc[0]*1e3]]),
           delimiter=',', header='phi,theta,f', comments='', fmt='%.6g')
