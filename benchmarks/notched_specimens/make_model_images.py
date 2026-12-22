"""Raster layers of the model figure (Graphics/fig_models.tex), one common style for both specimens:
light-grey element faces, dark element edges, white background, orthographic views.
  specimen A: exterior faces of the 3D SOLID185 mesh M3, rebuilt from the node formula of the APDL macro
  specimen B: meridional PLANE183 mesh M4 of the 40-deg model (specB_mesh_M4.npz: coords (r, axial), tri)
Each image is written without margins; its extent in mm is printed and used by the pgfplots axes.
usage: python make_model_images.py   -> results/spec{A,B}_{full,notch}.png"""
import numpy as np, matplotlib, os
from common import inp, RESULTS as OUT
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
FACE, EDGE = np.array([0.90, 0.90, 0.90]), '0.2'
def save(polys, colors, ext, fn, lw, width_in=6.0):
    w = width_in; h = w*(ext[3]-ext[2])/(ext[1]-ext[0])
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1])
    ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors=EDGE, linewidths=lw, antialiaseds=True))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.axis('off'); fig.savefig(fn, dpi=300); plt.close(fig)
    print(fn, 'extent (mm):', ext)
# ------------------------------- specimen A ------------------------------------------
# Exterior faces of mesh M3, rebuilt from the node formula of RUN_ELLIPSE20_M3_NODAL.mac
# (structured mesh NR x NTH x NZ = 12 x 288 x 240, radially morphed by the depression).
RI, RO, L, NA, NB_, ND, ALPHA, NR, NTH, NZ = 6.0, 7.5, 48.0, 3.0, 1.2, 0.50, np.radians(20.0), 12, 288, 240
th = 2*np.pi*np.arange(NTH+1)/NTH; z = -L/2 + L*np.arange(NZ+1)/NZ
TH, Z = np.meshgrid(th, z, indexing='ij'); W = np.where(TH > np.pi, TH-2*np.pi, TH)
s_ = RO*W; ua = Z*np.cos(ALPHA)+s_*np.sin(ALPHA); va = -Z*np.sin(ALPHA)+s_*np.cos(ALPHA)
e2 = (ua/NA)**2+(va/NB_)**2; dep = np.where(e2 < 1, ND*(1-e2)**2, 0.0)
def shell(r):                                          # quads of a structured (theta, z) surface
    Xs = np.stack([r*np.cos(TH), r*np.sin(TH), Z], -1)
    return np.stack([Xs[:-1, :-1], Xs[1:, :-1], Xs[1:, 1:], Xs[:-1, 1:]], 2).reshape(-1, 4, 3)
def cap(zc):                                           # annular end faces
    rr = RI + (RO-RI-dep[:, [0 if zc < 0 else -1]])*np.arange(NR+1)[None, :]/NR
    Xc = np.stack([rr*np.cos(th)[:, None], rr*np.sin(th)[:, None], np.full_like(rr, zc)], -1)
    return np.stack([Xc[:-1, :-1], Xc[1:, :-1], Xc[1:, 1:], Xc[:-1, 1:]], 2).reshape(-1, 4, 3)
P = np.vstack([shell(RO-dep), shell(np.full_like(dep, RI)), cap(-L/2), cap(L/2)])
                                             # (nf, 4, 3)
def view(az, el):
    a, e = np.radians(az), np.radians(el)
    w = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])      # towards the viewer
    u = np.array([-np.sin(a), np.cos(a), 0.0]); v = np.cross(w, u)
    return u, v, w
def render(P, az, el, ext, fn, lw, shade=0.0, light_t=(0.8, 0.6)):
    """Orthographic view. Faces keep the common light grey; with shade > 0 the faces are darkened or
    lightened according to the tilt of their normal with respect to the local radial direction of the
    undeformed tube, which makes the depression visible without shading the plain cylinder."""
    u, v, w = view(az, el)
    c = P.mean(1); nrm = np.cross(P[:, 2]-P[:, 0], P[:, 3]-P[:, 1]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    er = c*[1, 1, 0]; er /= np.maximum(np.linalg.norm(er, axis=1, keepdims=True), 1e-12)
    nrm *= np.where(np.sum(nrm*er, 1, keepdims=True) < 0, -1.0, 1.0)
    et = np.stack([-er[:, 1], er[:, 0], 0*er[:, 0]], -1)                     # circumferential direction
    tilt = light_t[0]*np.sum(nrm*et, 1) + light_t[1]*nrm[:, 2]                # zero on the plain cylinder
    inten = 1 + shade*np.clip(tilt, -1, 1)
    order = np.argsort(c@w)                                                    # painter's algorithm
    polys = np.stack([P@u, P@v], -1)[order]; cols = np.clip(FACE[None]*inten[order, None], 0, 1)
    save(polys, cols, ext, fn, lw)
render(P, 28, 22, (-9.5, 9.5, -27.5, 27.5), os.path.join(OUT, 'specA_full.png'), 0.05, shade=0.9)
c = P.mean(1); rc = np.hypot(c[:, 0], c[:, 1]); thc = np.degrees(np.arctan2(c[:, 1], c[:, 0]))
near = (rc > 6.8) & (np.abs(c[:, 2]) < 6.5) & (np.abs(thc) < 62)
render(P[near], 0, 0, (-4.6, 4.6, -5.2, 5.2), os.path.join(OUT, 'specA_notch.png'), 0.22, shade=1.1)
# ------------------------------- specimen B ------------------------------------------
M = np.load(inp('specB_mesh_M4.npz'), allow_pickle=False); xy = M['coords']; T = M['tri']
tri = np.stack([xy[T][:, :, 1], xy[T][:, :, 0]], -1)          # horizontal axis = axial z, vertical axis = r
cols = np.tile(FACE, (len(tri), 1))
save(tri, cols, (-24.0, 24.0, 5.6, 9.4), os.path.join(OUT, 'specB_full.png'), 0.06, width_in=12.0)
ct = tri.mean(1); m = (np.abs(ct[:, 0]+0.35) < 2.3) & (ct[:, 1] > 6.0)
save(tri[m], cols[m], (-2.3, 1.6, 6.0, 9.1), os.path.join(OUT, 'specB_notch.png'), 0.12)
