"""Paso 3: entrena Random Forest y SVM con trazos, y evalúa todos los métodos en eventos distintos.

Uso: python entrenar_evaluar.py <carpeta de la grabación> <carpeta de trabajo> <carpeta de resultados>
Coordenadas en píxeles de la imagen original (800 x 800).
"""
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cupy as cp
import numpy as np
from scipy import ndimage as sn
from skimage.draw import polygon
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import metodos as mt
from lector_tiff import abrir
from referencia import correr, reducir

def leer_trazos(trabajo):
    """Etiquetas manuales, en <carpeta de trabajo>/trazos.json. No se publican: vienen de grabaciones internas.

    Cada lista tiene elementos [cámara, frame, formas]:
      oscuro, escoria: rectángulos [x0, y0, x1, y1] para entrenar, o "todo" para usar la colada completa.
      referencia: polígonos amplios [[x, y], ...] alrededor de la fase oscura, en OTROS eventos, para evaluar.
    Dentro del polígono, el borde se fija a mitad de camino entre el brillo normal y el núcleo oscuro.
    """
    d = json.load(open(Path(trabajo) / "trazos.json", encoding="utf8"))
    return [{(c, i): formas for c, i, formas in d[k]} for k in ("oscuro", "escoria", "referencia")]


class Datos:
    def __init__(self, carpeta, trabajo):
        self.V = {c: abrir(carpeta, c, trabajo) for c in (1, 2, 3, 4)}
        self.Z = {c: dict(np.load(Path(trabajo) / f"ref_{c}.npz")) for c in self.V}
        # umbral fijo: un solo valor por cámara para toda la grabación
        self.fijo = {}
        for c, z in self.Z.items():
            niv = [np.median(m[r]) for m, r in zip(z["M"], z["roi"]) if r.any()]
            self.fijo[c] = mt.UMBRAL_REL * float(np.median(niv))

    def lote(self, c, idx):
        z, idx = self.Z[c], np.asarray(idx); todos = np.r_[idx, np.maximum(idx - 1, 0)]
        a = correr(reducir(cp.asarray(np.stack(self.V[c].bloque(todos)))), z["dy"][todos], z["dx"][todos]); k = z["kk"][idx]
        return a[:len(idx)], a[len(idx):], cp.asarray(z["roi"][k]), cp.asarray(z["M"][k])


    def ajuste(self, c, i):
        """Corrimiento (x, y) en píxeles de 400 x 400: los trazos se dibujaron sobre el frame sin estabilizar."""
        return int(self.Z[c]["dx"][i]), int(self.Z[c]["dy"][i])


def entrenar(D, oscuro, escoria):
    X, y = [], []; rng = np.random.default_rng(0)
    for lab, trazos in ((1, oscuro), (0, escoria)):
        for (c, i), rects in trazos.items():
            a, _, r, _ = D.lote(c, [i]); m = np.zeros((400, 400), bool)
            for q in ([(0, 0, 800, 800)] if rects == "todo" else rects):
                x0, y0, x1, y1 = (v // 2 for v in q); ax, ay = D.ajuste(c, i); m[max(y0 + ay, 0):y1 + ay, max(x0 + ax, 0):x1 + ax] = True
            m &= cp.asnumpy(r[0]); F = cp.asnumpy(mt.caracteristicas(a, r, mt.nivel_escoria(a, r))[0])[m]
            if lab == 0 and len(F) > 700:
                F = F[rng.choice(len(F), 700, replace=False)]
            X.append(F); y += [lab] * len(F)
    X, y = np.concatenate(X), np.array(y); print("Píxeles de entrenamiento: oscuro", (y == 1).sum(), "| escoria", (y == 0).sum())
    rf = RandomForestClassifier(50, max_depth=10, class_weight="balanced", random_state=0, n_jobs=-1).fit(X, y)
    esc = StandardScaler().fit(X); svc = SVC(C=10, class_weight="balanced").fit(esc.transform(X), y)
    print("Vectores de soporte de la SVM:", len(svc.support_vectors_))
    imp = rf.feature_importances_.reshape(3, 4); print("Importancia RF: intensidad %.2f, borde %.2f, textura %.2f" % (imp[:, 0].sum(), imp[:, 1].sum(), imp[:, 2:].sum()))
    # comprobación: la versión GPU debe dar lo mismo que scikit-learn
    P = X[rng.choice(len(X), 2000)]; bg, sg = mt.BosqueGPU(rf), mt.SvmGPU(esc, svc)
    print("GPU = scikit-learn:  RF %.4f   SVM %.4f" % ((cp.asnumpy(bg(cp.asarray(P))) == (rf.predict(P) == 1)).mean(), (cp.asnumpy(sg(cp.asarray(P))) == (svc.predict(esc.transform(P)) == 1)).mean()))
    return rf, esc, svc


def referencia_manual(a, r, M, poligonos, ajuste):
    p = np.zeros((400, 400), bool)
    for pts in poligonos:
        x, y = np.array(pts).T / 2 + np.array(ajuste)[:, None]; yy, xx = polygon(y, x, p.shape); p[yy, xx] = True
    p &= r; q = a / np.maximum(M, 1); nucleo = np.percentile(q[p], 5)
    return p & (q < (1 + nucleo) / 2)


def main(carpeta, trabajo, salida):
    salida = Path(salida); D = Datos(carpeta, trabajo); oscuro, escoria, referencia = leer_trazos(trabajo); rf, esc, svc = entrenar(D, oscuro, escoria)
    pickle.dump((rf, esc, svc), open(Path(trabajo) / "modelos.pkl", "wb")); bosque, svm = mt.BosqueGPU(rf), mt.SvmGPU(esc, svc); hilos = ThreadPoolExecutor(12)
    print("Umbral fijo por cámara:", {c: round(v) for c, v in D.fijo.items()})

    inter, union, porframe, guard = {n: 0 for n in mt.NOMBRES}, {n: 0 for n in mt.NOMBRES}, {n: [] for n in mt.NOMBRES}, {}
    for (c, i), pol in referencia.items():
        a, pv, r, M = D.lote(c, [i]); out = mt.aplicar(a, pv, r, M, D.fijo[c], bosque, svm, hilos); g = referencia_manual(*(cp.asnumpy(v[0]) for v in (a, r, M)), pol, D.ajuste(c, i))
        guard[f"{c}_{i}_img"], guard[f"{c}_{i}_ref"] = cp.asnumpy(a[0]), g
        for n, m in out.items():
            m = cp.asnumpy(m[0]); I, U = (m & g).sum(), (m | g).sum(); inter[n] += I; union[n] += U; porframe[n].append(I / max(U, 1)); guard[f"{c}_{i}_{n}"] = m
    np.savez_compressed(Path(trabajo) / "evaluacion.npz", **guard)

    muestra = json.load(open(salida / "muestra_ciega.json")); et = json.load(open(salida / "etiquetas_ciegas.json")); det = {n: [] for n in mt.NOMBRES}
    for c, i in muestra:
        for n, m in mt.aplicar(*D.lote(c, [i]), D.fijo[c], bosque, svm, hilos).items():
            det[n].append(int(m.sum()))
    si = np.isin(np.arange(len(muestra)), et["si"]); no = ~si & ~np.isin(np.arange(len(muestra)), et["dudoso"])
    res = {}
    print(f"\n{'Método':32s} IoU global  IoU mediana (mín–máx) | detecta {si.sum()} con fase / falsas alarmas en {no.sum()} sin fase")
    for n in mt.NOMBRES:
        d = np.array(det[n]) >= mt.AREA_MIN; p = porframe[n]
        res[n] = dict(iou=inter[n] / union[n], iou_med=float(np.median(p)), iou_min=min(p), iou_max=max(p), aciertos=int(d[si].sum()), con=int(si.sum()), falsas=int(d[no].sum()), sin=int(no.sum()),
                      por_frame={f"C{c} #{i}": round(float(v), 3) for (c, i), v in zip(referencia, p)}, area_muestra=det[n])
        print(f"{n:32s}   {res[n]['iou']:.2f}      {res[n]['iou_med']:.2f} ({min(p):.2f}–{max(p):.2f})        | {d[si].sum()}/{si.sum()}   {d[no].sum()}/{no.sum()}")
    json.dump(res, open(salida / "evaluacion.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
