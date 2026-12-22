"""SeAn-CP plane families of the published package, scored with the Table 1 parameters.

SeAn-CP (Sgamma et al., Int. J. Fatigue 182 (2024) 108191) restricts the search to three great circles: the planes
spanned by the eigenvectors of the largest and smallest eigenvalue of the strain range and of the two stress states
at the ends of that range. The families come from the published package (github.com/achiocca1/SeAn-CP, pinned at
commit a3ade97): its ``_anchors`` picks the pair of load cases with the largest Frobenius strain range and its
``_family_normals`` gives the circles, over the full half turn [0, pi).

What this layer changes, so that SeAn-CP and exact_cp are compared on the same problem:
- the damage parameter is the Table 1 one (``evaluate.py``), where the package scores FS_ext (shear amplitude of the
  path on each plane, Macaulay bracket), which is not the parameter of Table 1;
- the ranges are the drivers' prescribed pair: the package's pair is checked to be the same one (``same_pair``);
- sigma_nn,max is taken over all load cases, as in Table 1.
Each circle is sampled at ``nbeta`` angles and refined by ``nzoom`` local zooms (41 points, step / 20 each).
"""
import numpy as np
from seancp import SampledHistory
from seancp.core import _anchors, _family_normals
from evaluate import evaluate

QUARTER = np.array([0.0, np.pi/2])


def family_bases(tensors):
    """(v0, v1) of each tensor, (B, 3) each: n(beta) = cos(beta) v0 + sin(beta) v1 is the package's family."""
    V = np.array([_family_normals(T, QUARTER) for T in tensors])
    return V[:, 0], V[:, 1]


def anchors(sig, eps):
    """Strain range and the two stress states of the package's anchor pair, per point: (B, 3, 3) each."""
    out = [_anchors(SampledHistory(s, e), None)[:3] for s, e in zip(sig, eps)]
    return tuple(np.array(x) for x in zip(*out))


def seancp_many(name, de, ds, sig, eps, mat, nbeta=360, nzoom=2):
    """Maximum of criterion ``name`` over the three SeAn-CP circles of each point.

    de, ds: the drivers' strain and stress ranges (B, 3, 3); sig, eps: load cases (B, N, 3, 3).
    Returns fmax (B,), per-circle maxima (B, 3), the maximizing normal (B, 3), same_pair (B,) bool.
    """
    B = len(de); ar = np.arange(B)
    diff, s0, s1 = anchors(sig, eps)
    same_pair = np.isclose(np.abs(diff), np.abs(de), rtol=0, atol=1e-12*np.abs(de).max()).all(axis=(1, 2))
    v0, v1 = zip(*(family_bases(T) for T in (diff, s0, s1)))
    v0, v1 = np.stack(v0, 1), np.stack(v1, 1)                                    # (B, 3 circles, 3)
    beta = np.broadcast_to(np.linspace(0, np.pi, nbeta, endpoint=False), (B, 3, nbeta)); h = np.pi/nbeta
    for it in range(nzoom + 1):
        n = np.cos(beta)[..., None]*v0[:, :, None, :] + np.sin(beta)[..., None]*v1[:, :, None, :]
        f = evaluate(name, n.reshape(B, -1, 3), de, ds, sig, mat).reshape(beta.shape)
        j = f.argmax(2)
        bstar = np.take_along_axis(beta, j[..., None], 2)[..., 0]
        fstar = np.take_along_axis(f, j[..., None], 2)[..., 0]
        if it < nzoom:
            beta = bstar[..., None] + np.linspace(-h, h, 41)[None, None, :]; h = h/20
    jp = fstar.argmax(1)
    nb = np.cos(bstar[ar, jp])[:, None]*v0[ar, jp] + np.sin(bstar[ar, jp])[:, None]*v1[ar, jp]
    return fstar.max(1), fstar, nb, same_pair
