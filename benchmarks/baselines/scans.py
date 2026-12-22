"""Plane scans used as baselines: a quasi-uniform Fibonacci set (the cost baseline) and an angular grid with an
optional local zoom (Andrea Chiocca's scan of the Results draft). Both evaluate the batched Table 1 parameters of
``evaluate.py``. The reference for accuracy is ``exact_cp.reference.grid_maximum``, not these scans."""
import numpy as np
from evaluate import evaluate, sph

def scan_grid(step_deg):
    th = np.radians(np.arange(0, 90 + 1e-9, step_deg)); ph = np.radians(np.arange(0, 360 - 1e-9, step_deg))
    TH, PH = np.meshgrid(th, ph, indexing='ij')
    return TH.ravel(), PH.ravel()

def fibonacci_normals(n):
    """n plane normals distributed almost uniformly (equal area per point) on the half sphere
    (Fibonacci lattice); n and -n define the same plane, so the half sphere covers all orientations."""
    i = np.arange(n) + 0.5
    z = i/n; phi = i*np.pi*(3.0 - np.sqrt(5.0))
    r = np.sqrt(1 - z*z)
    return np.stack([r*np.cos(phi), r*np.sin(phi), z], -1)

def scan_fib(name, de, ds, sig, mat, nplanes=1000, chunk=None):
    """Standard plane scanning on a quasi-uniform set of `nplanes` orientations (no refinement)."""
    B = len(de); g = fibonacci_normals(nplanes)
    if chunk is None: chunk = max(1, int(4e6/(nplanes*sig.shape[1])))
    fmax = np.zeros(B); nbest = np.zeros((B, 3))
    for s in range(0, B, chunk):
        sl = slice(s, s+chunk); b = len(de[sl])
        f = evaluate(name, np.broadcast_to(g, (b, nplanes, 3)), de[sl], ds[sl], sig[sl], mat)
        j = f.argmax(1); fmax[sl] = f[np.arange(b), j]; nbest[sl] = g[j]
    return fmax, nbest

def scan_many(name, de, ds, sig, mat, step_deg=2.0, nzoom=0, ntop=4, chunk=None):
    """Plane scan on a (step x step) grid of the half sphere for many material points.
    nzoom > 0 adds a local zoom refinement around the best `ntop` grid points
    (used only to build the reference; the plain scan has nzoom = 0)."""
    B = len(de); th, ph = scan_grid(step_deg); G = len(th)
    if chunk is None:
        chunk = max(1, int(4e6/(G*sig.shape[1])))
    fmax = np.zeros(B); nbest = np.zeros((B, 3)); ngrid = sph(th, ph)
    for s in range(0, B, chunk):
        sl = slice(s, s+chunk); b = len(de[sl])
        f = evaluate(name, np.broadcast_to(ngrid, (b, G, 3)), de[sl], ds[sl], sig[sl], mat)
        if nzoom == 0:
            j = f.argmax(1); fmax[sl] = f[np.arange(b), j]; nbest[sl] = ngrid[j]; continue
        top = np.argsort(f, 1)[:, -ntop:]                                   # (b, ntop)
        t0, p0 = th[top], ph[top]; h = np.radians(step_deg)
        fb = np.take_along_axis(f, top, 1)
        for _ in range(nzoom):
            u = np.linspace(-h, h, 11)
            T = (t0[..., None, None] + u[None, None, :, None]) + 0*u[None, None, None, :]
            P = (p0[..., None, None] + u[None, None, None, :]/np.maximum(np.sin(t0), 0.05)[..., None, None]) + 0*u[None, None, :, None]
            nn = sph(T.reshape(b, -1), P.reshape(b, -1))
            ff = evaluate(name, nn, de[sl], ds[sl], sig[sl], mat).reshape(b, ntop, -1)
            j = ff.argmax(2)
            better = np.take_along_axis(ff, j[..., None], 2)[..., 0]
            t0 = np.take_along_axis(T.reshape(b, ntop, -1), j[..., None], 2)[..., 0]
            p0 = np.take_along_axis(P.reshape(b, ntop, -1), j[..., None], 2)[..., 0]
            fb = np.maximum(fb, better); h = h/5
        j = fb.argmax(1); fmax[sl] = fb[np.arange(b), j]
        nbest[sl] = sph(t0[np.arange(b), j], p0[np.arange(b), j])
    return fmax, nbest
