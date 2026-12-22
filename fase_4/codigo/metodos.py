"""Paso 2: los métodos de la Fase 3, aplicados a un lote de frames en la GPU.

Todos responden lo mismo: ¿qué píxeles de la colada son "fase oscura" (candidata a blíster)?
La clasificación se basa en la intensidad. El área solo descarta el ruido de pocos píxeles (AREA_MIN).
Entrada: a (lote, 400, 400) en cuentas, r (ROI de la colada), M (brillo normal de la colada).
"""
import cupy as cp
import cupyx.scipy.ndimage as nd
import numpy as np
from skimage.segmentation import watershed

UMBRAL_REL = 0.65        # valor de partida: hay que calibrarlo para cada filtro y exposición
AREA_MIN = 12            # píxeles a 400 x 400 (48 a resolución completa)
NBINS = 256              # histograma de 16 en 16 cuentas (los datos tienen 256 niveles)


def nivel_escoria(a, r):
    """Mediana de la intensidad dentro de la colada, para cada frame."""
    q = cp.where(r, a, cp.nan).reshape(len(a), -1)
    return cp.nanmedian(q, axis=1)[:, None, None]


def histogramas(a, r):
    n = len(a); b = cp.clip(a / 16, 0, NBINS - 1).astype(cp.int32) + NBINS * cp.arange(n)[:, None, None]
    return cp.bincount(b[r], minlength=n * NBINS).reshape(n, NBINS).astype(cp.float64)


def umbral_otsu(h):
    x = cp.arange(NBINS) + .5
    w0 = cp.cumsum(h, 1); w1 = w0[:, -1:] - w0; m0 = cp.cumsum(h * x, 1)
    v = w0 * w1 * (m0 / cp.maximum(w0, 1) - (m0[:, -1:] - m0) / cp.maximum(w1, 1)) ** 2
    return (16. * (cp.argmax(v, 1) + 1))[:, None, None]


def umbral_kmeans(h, vueltas=25):
    """K-means con 3 grupos (oscuro, medio, claro); devuelve el límite entre oscuro y medio."""
    x = cp.arange(NBINS) + .5; ac = cp.cumsum(h, 1) / cp.maximum(h.sum(1, keepdims=True), 1)
    c = cp.stack([(cp.argmax(ac >= p, 1) + .5) for p in (.02, .5, .9)], 1).astype(cp.float64)
    for _ in range(vueltas):
        g = cp.argmin(cp.abs(x[None, :, None] - c[:, None, :]), 2)
        for k in range(3):
            w = h * (g == k); s = w.sum(1); c[:, k] = cp.where(s > 0, (w * x).sum(1) / cp.maximum(s, 1), c[:, k])
    return (16. * (c[:, 0] + c[:, 1]) / 2)[:, None, None]


def componentes(m, a=None, s=None, contraste=None):
    """Apertura en cruz 3x3 y luego solo componentes con área >= AREA_MIN (y, si se pide, suficientemente oscuros)."""
    cruz = cp.zeros((1, 3, 3), bool); cruz[0, 1] = True; cruz[0, :, 1] = True
    m = nd.binary_opening(m, structure=cruz)
    vec = cp.zeros((3, 3, 3), bool); vec[1] = True               # vecinos solo dentro del mismo frame
    etq, n = nd.label(m, structure=vec)
    if int(n) == 0:
        return m
    area = cp.bincount(etq.ravel(), minlength=int(n) + 1); ok = area >= AREA_MIN
    if contraste is not None:
        ok &= cp.bincount(etq.ravel(), weights=(a / s).ravel(), minlength=int(n) + 1) / cp.maximum(area, 1) < contraste
    ok[0] = False
    return ok[etq]


def sauvola(a, r, s, w=51, k=0.2):
    x = cp.where(r, a, s); m = nd.uniform_filter(x, (1, w, w)); d = cp.sqrt(cp.maximum(nd.uniform_filter(x * x, (1, w, w)) - m * m, 0))
    R = cp.max(d, axis=(1, 2), keepdims=True)
    return r & (a < m * (1 + k * (d / cp.maximum(R, 1) - 1)))


def caracteristicas(a, r, s):
    """Como en la Fase 3: intensidad, borde y textura a 3 escalas (12 números por píxel)."""
    x = cp.where(r, a, s) / s; f = []
    for t in (1, 2, 4):
        f.append(nd.gaussian_filter(x, (0, t, t)))
        gy, gx = (nd.gaussian_filter(x, (0, t, t), order=o) for o in ((0, 1, 0), (0, 0, 1)))
        yy, xx, xy = (nd.gaussian_filter(x, (0, t, t), order=o) for o in ((0, 2, 0), (0, 0, 2), (0, 1, 1)))
        f.append(cp.sqrt(gx * gx + gy * gy))
        tr, di = (yy + xx) / 2, cp.sqrt(((yy - xx) / 2) ** 2 + xy ** 2); f += [tr + di, tr - di]
    return cp.stack(f, -1).astype(cp.float32)


class BosqueGPU:
    """Evalúa en la GPU un RandomForestClassifier entrenado con scikit-learn."""
    def __init__(self, rf):
        m = max(e.tree_.node_count for e in rf.estimators_); T = len(rf.estimators_); self.prof = max(e.tree_.max_depth for e in rf.estimators_)
        izq, der, car = (np.zeros((T, m), np.int32) for _ in range(3)); um, p = (np.zeros((T, m), np.float32) for _ in range(2))
        for i, e in enumerate(rf.estimators_):
            t = e.tree_; n = t.node_count; yo = np.arange(n); hoja = t.children_left < 0
            izq[i, :n] = np.where(hoja, yo, t.children_left); der[i, :n] = np.where(hoja, yo, t.children_right)
            car[i, :n] = np.where(hoja, 0, t.feature); um[i, :n] = t.threshold; p[i, :n] = t.value[:, 0, 1] / t.value[:, 0].sum(1)
        base = (np.arange(T) * m)[:, None].astype(np.int32)
        self.izq, self.der, self.car, self.um, self.p = (cp.asarray(v.ravel()) for v in (izq + base, der + base, car, um, p)); self.raiz = cp.asarray(base.ravel())

    def __call__(self, X):
        out = cp.empty(len(X), bool)
        for i in range(0, len(X), 400_000):
            x = X[i:i + 400_000]; nodo = cp.tile(self.raiz, (len(x), 1)); fila = cp.arange(len(x), dtype=cp.int32)[:, None] * x.shape[1]; pl = x.ravel()
            for _ in range(self.prof):
                nodo = cp.where(pl[fila + self.car[nodo]] <= self.um[nodo], self.izq[nodo], self.der[nodo])
            out[i:i + 400_000] = self.p[nodo].mean(1) > .5
        return out


class SvmGPU:
    """Evalúa en la GPU una SVC con kernel RBF de scikit-learn (con StandardScaler)."""
    def __init__(self, esc, svc):
        self.m, self.d = cp.asarray(esc.mean_, cp.float32), cp.asarray(esc.scale_, cp.float32)
        self.v, self.a = cp.asarray(svc.support_vectors_, cp.float32), cp.asarray(svc.dual_coef_[0], cp.float32)
        self.b, self.g = float(svc.intercept_[0]), float(svc._gamma); self.v2 = (self.v ** 2).sum(1)

    def __call__(self, X):
        out = cp.empty(len(X), bool)
        for i in range(0, len(X), 200_000):
            x = (X[i:i + 200_000] - self.m) / self.d
            out[i:i + 200_000] = cp.exp(-self.g * ((x ** 2).sum(1)[:, None] + self.v2 - 2 * x @ self.v.T)) @ self.a + self.b > 0
        return out


def watershed_frame(q, r):
    """Marcadores automáticos: semilla oscura (< 0,50 de lo normal) y semilla escoria (> 0,85)."""
    osc = r & (q < .50)
    if osc.sum() < 5:                                            # sin semilla oscura no hay región que inundar
        return np.zeros(q.shape, bool)
    yy, xx = np.nonzero(r); z = np.s_[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    gy, gx = np.gradient(q[z]); mk = np.zeros(q[z].shape, np.int32); mk[(r & (q > .85))[z]] = 1; mk[osc[z]] = 2
    sal = np.zeros(q.shape, bool); sal[z] = watershed(np.hypot(gx, gy), mk, mask=r[z]) == 2
    return sal


NOMBRES = ["Umbral fijo", "Otsu", "K-means (3 grupos)", "Sauvola", "Diferencia de frames", "Random Forest", "SVM (RBF)",
           "Otsu + morfología + forma", "Watershed con marcadores", "Umbral relativo + morfología"]


def aplicar(a, previo, r, M, umbral_fijo, bosque, svm, hilos):
    """Devuelve {método: máscara} para un lote."""
    s = nivel_escoria(a, r); h = histogramas(a, r); ot = r & (a < umbral_otsu(h)); q = cp.where(r, a / cp.maximum(M, 1), 1)
    X = caracteristicas(a, r, s)[r]; out = {}
    out["Umbral fijo"] = r & (a < umbral_fijo)
    out["Otsu"] = ot
    out["K-means (3 grupos)"] = r & (a < umbral_kmeans(h))
    out["Sauvola"] = sauvola(a, r, s)
    out["Diferencia de frames"] = r & (cp.abs(a - previo) > .15 * s)
    for nom, mod in (("Random Forest", bosque), ("SVM (RBF)", svm)):
        m = cp.zeros(a.shape, bool); m[r] = mod(X); out[nom] = m
    out["Otsu + morfología + forma"] = componentes(ot, a, s, contraste=.70)
    out["Watershed con marcadores"] = cp.asarray(np.stack(list(hilos.map(watershed_frame, cp.asnumpy(q), cp.asnumpy(r)))))
    out["Umbral relativo + morfología"] = componentes(r & (q < UMBRAL_REL))
    return out
