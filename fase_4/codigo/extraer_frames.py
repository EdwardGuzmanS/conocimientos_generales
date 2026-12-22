"""Paso 5: guarda la clasificación en CSV, agrupa las detecciones en eventos, cruza las cuatro cámaras y extrae los frames candidatos.

Un evento cuenta solo si lo ven al menos 2 cámaras (con hasta 25 frames de diferencia: no están sincronizadas).
Uso: python extraer_frames.py <carpeta de la grabación> <carpeta de trabajo> <carpeta de resultados> <carpeta de salida>
"""
import csv
import sys
from pathlib import Path

import numpy as np
import tifffile

import metodos as mt
from lector_tiff import abrir

SEPARACION = 25          # frames sin detección que separan dos eventos
AREA_ENTREGA = 0.5       # % mínimo de la colada para que el frame sirva de ejemplo
DISTANCIA = 45           # frames entre dos ejemplos (más que un bloque repetido de 31 + el desfase entre cámaras)
GUARDA = 30              # se ignoran los frames pegados a una obstrucción o a un tramo sin colada


def lejos_de_obstruccion(z):
    return np.convolve(z["estado"] != "valido", np.ones(2 * GUARDA + 1), "same") == 0


def eventos_camara(z, rep):
    pct = 100 * z["A"][:, -1] / np.maximum(z["roi"], 1); lejos = lejos_de_obstruccion(z)
    f = np.flatnonzero(lejos & (rep < 0) & (z["A"][:, -1] >= mt.AREA_MIN)); g = np.split(f, np.flatnonzero(np.diff(f) > SEPARACION) + 1) if len(f) else []
    return pct, [(int(v[0]), int(v[-1]), int(v[np.argmax(pct[v])])) for v in g]


def main(carpeta, trabajo, resultados, salida):
    Z = {c: dict(np.load(Path(trabajo) / f"clas_{c}.npz")) for c in (1, 2, 3, 4)}; P, E = {}, []
    R = {c: np.load(Path(trabajo) / f"rep_{c}.npy") for c in Z}
    for c in Z:
        P[c], ev = eventos_camara(Z[c], R[c]); E += [(a, b, p, c) for a, b, p in ev]
        csv_camara(Path(resultados) / f"clasificacion_Camera{c}.csv", Z[c], R[c], np.load(Path(trabajo) / f"ref_{c}.npz"))
    E.sort(); grupos = []
    for e in E:                                               # une eventos que se traslapan entre cámaras
        if grupos and e[0] <= max(x[1] for x in grupos[-1]) + SEPARACION:
            grupos[-1].append(e)
        else:
            grupos.append([e])
    buenos = [g for g in grupos if len({x[3] for x in g}) >= 2]
    print(f"Eventos: {len(grupos)} en total, {len(buenos)} vistos por 2 o más cámaras")
    filas = []
    for k, g in enumerate(buenos, 1):
        mejor = {}
        for a, b, p, c in g:
            if c not in mejor or P[c][p] > P[c][mejor[c]]:
                mejor[c] = p
        filas.append(dict(evento=k, inicio=min(x[0] for x in g), fin=max(x[1] for x in g), camaras=len(mejor),
                          **{f"frame_max_C{q}": mejor.get(q, "") for q in Z}, **{f"area_max_C{q}_pct": round(float(P[q][mejor[q]]), 2) if q in mejor else "" for q in Z}))
    guardar(Path(resultados) / "eventos_candidatos.csv", filas)

    # frames a entregar: los de mayor área, en momentos separados por al menos DISTANCIA frames
    cand = sorted(((float(P[c][f]), c, int(f)) for c in Z for f in np.flatnonzero((Z[c]["A"][:, -1] >= mt.AREA_MIN) & (R[c] < 0))
                   if P[c][f] >= AREA_ENTREGA and any(x[3] == c and x[0] <= f <= x[1] for g in buenos for x in g)), reverse=True)
    elegidos = []
    for p, c, f in cand:
        if all(abs(f - q[2]) >= DISTANCIA for q in elegidos):
            elegidos.append((p, c, f))
    Path(salida).mkdir(parents=True, exist_ok=True); V = {c: abrir(carpeta, c, trabajo) for c in Z}; sel = []
    for p, c, f in sorted(elegidos, key=lambda q: q[2]):
        ev = next(d["evento"] for d in filas if d["inicio"] <= f <= d["fin"]); nombre = f"2026-05-06_Camera{c}_frame{f:05d}_ev{ev:02d}.tif"
        tifffile.imwrite(Path(salida) / nombre, V[c].frame(f), compression="zlib", metadata={"camara": c, "frame": f})
        sel.append(dict(archivo=nombre, camara=c, frame=f, evento=ev, area_oscura_pct=round(p, 2), brillo_relativo=round(float(Z[c]["osc"][f]), 2), revisado_por_especialista="", observacion=""))
    guardar(Path(resultados) / "frames_candidatos.csv", sel); print(f"Frames extraídos: {len(sel)}")
    return filas, sel


def csv_camara(ruta, z, rep, ref):
    """Una fila por frame: estado, corrimiento y % de fase oscura según cada método."""
    dy, dx, coma = ref["dy"].astype(int), ref["dx"].astype(int), lambda x, d: f"{x:.{d}f}".replace(".", ",")
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";"); lejos = lejos_de_obstruccion(z)
        w.writerow(["frame", "estado", "repetido_de", "corrimiento_x_px", "corrimiento_y_px", "area_colada_px"] + [f"% {m}" for m in mt.NOMBRES] + ["fase_oscura", "brillo_relativo"])
        for i, e in enumerate(z["estado"]):
            if e != "valido":
                w.writerow([i, e] + [""] * (len(mt.NOMBRES) + 6)); continue
            hay = z["A"][i, -1] >= mt.AREA_MIN; dicho = ("si" if hay else "no") if lejos[i] else "descartado (transicion)"
            w.writerow([i, e, rep[i] if rep[i] >= 0 else "", 2 * dx[i], 2 * dy[i], 4 * z["roi"][i]] + [coma(100 * x / z["roi"][i], 3) for x in z["A"][i]]
                       + [dicho, coma(z["osc"][i], 2) if hay else ""])


def guardar(ruta, filas):
    with open(ruta, "w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, filas[0].keys(), delimiter=";"); w.writeheader()
        w.writerows([{q: str(v).replace(".", ",") if isinstance(v, float) else v for q, v in f.items()} for f in filas])


if __name__ == "__main__":
    main(*sys.argv[1:5])
