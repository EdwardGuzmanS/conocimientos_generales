"""Paso 4: aplica todos los métodos a TODOS los frames de las cuatro cámaras (el paso 5 los pasa a CSV).

Uso: python clasificar_todo.py <carpeta de la grabación> <carpeta de trabajo>
"""
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cupy as cp
import numpy as np

import metodos as mt
from entrenar_evaluar import Datos

LOTE = 48


def main(carpeta, trabajo):
    D = Datos(carpeta, trabajo); rf, esc, svc = pickle.load(open(Path(trabajo) / "modelos.pkl", "rb"))
    bosque, svm, hilos = mt.BosqueGPU(rf), mt.SvmGPU(esc, svc), ThreadPoolExecutor(12)
    for c in (1, 2, 3, 4):
        t0 = time.time(); z = D.Z[c]; n = len(z["estado"]); A = np.zeros((n, len(mt.NOMBRES)), np.int32); roi = np.zeros(n, np.int32); osc = np.full(n, np.nan)
        validos = np.flatnonzero(z["estado"] == "valido")
        for j in range(0, len(validos), LOTE):
            idx = validos[j:j + LOTE]; a, pv, r, M = D.lote(c, idx); out = mt.aplicar(a, pv, r, M, D.fijo[c], bosque, svm, hilos)
            A[idx] = np.stack([cp.asnumpy(out[m].sum((1, 2))) for m in mt.NOMBRES], 1); roi[idx] = cp.asnumpy(r.sum((1, 2)))
            m = out[mt.NOMBRES[-1]]; osc[idx] = cp.asnumpy(cp.where(m, a / cp.maximum(M, 1), 0).sum((1, 2)) / cp.maximum(m.sum((1, 2)), 1))
            if j % (LOTE * 60) == 0:
                cp.get_default_memory_pool().free_all_blocks()
        np.savez(Path(trabajo) / f"clas_{c}.npz", A=A, roi=roi, osc=osc, estado=z["estado"])
        d = A[validos] >= mt.AREA_MIN
        print(f"Cámara {c}: {len(validos)} frames válidos de {n} en {time.time() - t0:.0f} s | frames con detección: " + ", ".join(f"{m} {100 * d[:, k].mean():.1f} %" for k, m in enumerate(mt.NOMBRES)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
