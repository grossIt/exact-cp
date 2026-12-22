"""Load the NODAL unit-influence fields (p*, F*, T*) of the _FINAL runs into compact npz files.
Tensor storage: (n_nodes, 3 bases, 3, 3); strain stored as TENSOR strain (engineering shear / 2).
Keys: sig, eps, elem (= node id, name kept for compatibility), xyz.
usage: python load_fe.py <folder with 05_RUN_inclined_elliptical_notch_UNIT and 12_RUN_ALL_ROTATIONS>
       -> inputs/ell20.npz, inputs/v40.npz (the ANSYS results are not distributed; the npz files are)"""
import os, sys
import numpy as np, pandas as pd
from common import inp
U = os.path.join(sys.argv[1], '')

def to_tensor(c, shear_half):
    xx, yy, zz, xy, yz, xz = c.T                       # APDL component order
    f = 0.5 if shear_half else 1.0
    T = np.zeros((len(c), 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = xx, yy, zz
    T[:, 0, 1] = T[:, 1, 0] = f*xy; T[:, 1, 2] = T[:, 2, 1] = f*yz; T[:, 0, 2] = T[:, 2, 0] = f*xz
    return T

def build(sfile, efile, cfile, icase, inode, icomp, cnode, icoord, out):
    rd = lambda f: pd.read_csv(f, header=None, skiprows=1, skipinitialspace=True).values
    S, E, C = rd(sfile), rd(efile), rd(cfile)
    if cnode > 0: C = C[C[:, cnode-1] == 1]            # coordinates repeated per case: keep case 1
    nodes = np.unique(S[:, inode]).astype(int); n = len(nodes)
    sig = np.zeros((n, 3, 3, 3)); eps = np.zeros((n, 3, 3, 3))
    for b in (1, 2, 3):
        ms, me = S[:, icase] == b, E[:, icase] == b
        os_, oe = np.argsort(S[ms, inode]), np.argsort(E[me, inode])
        assert np.array_equal(S[ms, inode][os_].astype(int), nodes) and np.array_equal(E[me, inode][oe].astype(int), nodes)
        sig[:, b-1] = to_tensor(S[ms][os_][:, icomp:icomp+6], False); eps[:, b-1] = to_tensor(E[me][oe][:, icomp:icomp+6], True)
    oc = np.argsort(C[:, cnode]); assert np.array_equal(C[oc, cnode].astype(int), nodes)
    np.savez(out, sig=sig, eps=eps, elem=nodes, xyz=C[oc][:, icoord:icoord+3])
    tr = np.trace(sig, axis1=2, axis2=3)[..., None, None]
    rel = np.abs(((1.3)*sig - 0.3*tr*np.eye(3))/210000.0 - eps).max()/np.abs(eps).max()
    print(out, n, 'nodes; Hooke residual (rel. to max strain) =', rel)

A, B = U+'05_RUN_inclined_elliptical_notch_UNIT/_FINAL/', U+'12_RUN_ALL_ROTATIONS/_FINAL/'
build(A+'ell20_nodal_stress.csv', A+'ell20_nodal_strain.csv', A+'ell20_nodal_coordinates.csv', 0, 1, 2, 0, 1, inp('ell20.npz'))
build(B+'v40_gauge_stress.csv', B+'v40_gauge_strain.csv', B+'v40_gauge_coordinates.csv', 1, 2, 3, 2, 3, inp('v40.npz'))
