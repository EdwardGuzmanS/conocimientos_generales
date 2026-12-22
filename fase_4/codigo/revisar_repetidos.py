"""Paso 0: busca frames repetidos exactamente (mismos bytes) dentro de cada TIFF.

Uso: python revisar_repetidos.py <carpeta de la grabación> <carpeta de trabajo>
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

from lector_tiff import abrir


def main(carpeta, trabajo):
    for c in (1, 2, 3, 4):
        V = abrir(carpeta, c, trabajo); primero, rep, brillo = {}, np.full(len(V), -1, np.int32), np.zeros(len(V), bool)

        def firma(i):
            f = V.frame(i); return hashlib.blake2b(f.tobytes(), digest_size=16).digest(), int((f[::4, ::4] > 400).sum()) > 1250
        for i, (h, b) in enumerate(V._ex.map(firma, range(len(V)))):
            brillo[i] = b
            if b:                                    # los frames negros son iguales entre sí: no cuentan
                rep[i] = primero.setdefault(h, i) if h in primero else -1
                primero.setdefault(h, i)
        np.save(Path(trabajo) / f"rep_{c}.npy", rep); r = np.flatnonzero(rep >= 0)
        bloques = np.split(r, np.flatnonzero(np.diff(r) > 1) + 1)
        print(f"Cámara {c}: {len(r)} repetidos de {brillo.sum()} con colada ({100 * len(r) / brillo.sum():.1f} %), en {len(bloques)} bloques; largo más común: {np.bincount([len(b) for b in bloques]).argmax()} frames", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
