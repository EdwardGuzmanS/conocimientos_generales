"""Paso 1: ¿cómo se ve la colada normalmente en cada momento, y qué frames son utilizables?

Cada 150 frames se calcula la mediana de 31 frames válidos cercanos. Como el blíster y las manchas se
mueven, la mediana los borra y deja la colada "normal": su contorno (ROI) y su brillo.
Uso: python referencia.py <carpeta de la grabación> <carpeta de trabajo>
"""
import sys
from pathlib import Path

import cupy as cp
import cupyx.scipy.ndimage as nd
import numpy as np
from scipy import ndimage as sn

from lector_tiff import abrir

BORDE = 400      # cuentas que separan el material incandescente del fondo
PASO = 150
IOU_VALIDO = 0.80


def reducir(a):
    """Promedia bloques de 2 x 2 píxeles: 800 x 800 -> 400 x 400."""
    return a.astype(cp.float32).reshape(len(a), 400, 2, 400, 2).mean((2, 4))


def desplazamiento(a, M, maximo=15):
    """La cámara vibra: estima cuántos píxeles se corrió cada frame respecto de la referencia (correlación con FFT).

    Se compara solo el contorno (imagen recortada a 600 cuentas y filtrada), no el interior de la colada.
    """
    def contorno(x):
        x = cp.minimum(x, 600) / 600
        return x - nd.gaussian_filter(x, (0, 4, 4))
    c = cp.fft.irfft2(cp.fft.rfft2(contorno(M)) * cp.conj(cp.fft.rfft2(contorno(a))), s=(400, 400))
    c = cp.roll(c, (maximo, maximo), (1, 2))[:, :2 * maximo + 1, :2 * maximo + 1]
    p = cp.argmax(c.reshape(len(a), -1), 1)
    return cp.asnumpy(p // (2 * maximo + 1)) - maximo, cp.asnumpy(p % (2 * maximo + 1)) - maximo


def correr(a, dy, dx):
    return cp.stack([cp.roll(f, (int(y), int(x)), (0, 1)) for f, y, x in zip(a, dy, dx)])


def trozos_grandes(m, minimo=800):
    """Conserva todos los trozos grandes: un objeto fijo puede partir la colada en dos."""
    etq, n = sn.label(m)
    return np.isin(etq, 1 + np.flatnonzero(sn.sum(m, etq, range(1, n + 1)) >= minimo))


def main(carpeta, trabajo):
    for c in (1, 2, 3, 4):
        V = abrir(carpeta, c, trabajo); n = len(V)
        area = np.concatenate([cp.asnumpy((cp.asarray(np.stack(V.bloque(range(i, min(n, i + 96))))) > BORDE).sum((1, 2)))
                               for i in range(0, n, 96)])
        nodos = np.arange(0, n, 50)
        esp = [area[max(0, i - 900):i + 900] for i in nodos]
        esp = np.interp(np.arange(n), nodos, [np.median(v[v > 20000]) if (v > 20000).any() else 0 for v in esp])
        ok = (area > .85 * esp) & (area < 1.12 * esp) & (area > 20000)
        bordes = np.flatnonzero(np.diff(np.r_[0, area < .5 * esp, 0].astype(int))).reshape(-1, 2)
        cortes = [0] + [int(a + b) // 2 for a, b in bordes if b - a > 60] + [n]
        tramo = np.searchsorted(cortes, np.arange(n), side="right")

        centros = np.arange(PASO // 2, n, PASO)
        M = np.zeros((len(centros), 400, 400), np.float32); roi = np.zeros(M.shape, bool); cont = roi.copy()
        for k, ce in enumerate(centros):
            v = np.flatnonzero(ok & (tramo == tramo[ce])); v = v[np.abs(v - ce) < 600]
            if len(v) < 30:
                continue
            sel = v[np.linspace(0, len(v) - 1, 31).astype(int)]
            M[k] = cp.asnumpy(cp.median(reducir(cp.asarray(np.stack(V.bloque(sel)))), axis=0))
            r = trozos_grandes(sn.binary_fill_holes(M[k] > BORDE))
            cont[k] = sn.binary_erosion(r, iterations=3)
            r &= M[k] > .7 * np.median(M[k][r])                 # quita el borde fijo en penumbra (humo)
            roi[k] = sn.binary_erosion(trozos_grandes(r), iterations=3)

        kk = np.minimum(np.arange(n) // PASO, len(centros) - 1)
        Rg, iou, dy, dx = cp.asarray(cont), np.zeros(n, np.float32), np.zeros(n, np.int8), np.zeros(n, np.int8)
        for i in range(0, n, 96):                               # ¿el frame calza con el contorno esperado?
            idx = np.arange(i, min(n, i + 96)); r = Rg[kk[idx]]; f = reducir(cp.asarray(np.stack(V.bloque(idx))))
            dy[idx], dx[idx] = desplazamiento(f, cp.asarray(M[kk[idx]])); m = correr(f, dy[idx], dx[idx]) > BORDE
            fuera = m & ~nd.maximum_filter(r.astype(cp.uint8), size=(1, 13, 13)).astype(bool)
            iou[idx] = cp.asnumpy((m & r).sum((1, 2)) / cp.maximum(r.sum((1, 2)) + fuera.sum((1, 2)), 1))
        estado = np.where(area < 20000, "sin_colada", np.where(iou >= IOU_VALIDO, "valido", "obstruido"))
        np.savez_compressed(Path(trabajo) / f"ref_{c}.npz", M=M, roi=roi, kk=kk, iou=iou, area=area, estado=estado, dy=dy, dx=dx)
        print(f"Cámara {c}:", dict(zip(*np.unique(estado, return_counts=True))), flush=True)
        v = estado == "valido"; d = 2 * np.hypot(dy, dx)[v]
        print(f"   corrimiento: {100 * (d >= 4).mean():.1f} % de los frames >= 4 px; máximo {d.max():.0f} px", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
