"""Lector de los TIFF multipágina de la Fase 4 (BigTIFF, 16 bits, compresión ZSTD).

Cada archivo pesa ~2 GB comprimido (~22 GB descomprimido), así que no se carga completo:
se guarda una vez la posición de cada frame y después se leen solo los que se piden, en paralelo.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagecodecs
import numpy as np
import tifffile


class Video:
    def __init__(self, ruta, cache, hilos=12):
        self.ruta = Path(ruta)
        indice = Path(cache) / f"indice_{self.ruta.stem}.npz"
        if not indice.exists():
            with tifffile.TiffFile(self.ruta) as t:      # recorrido secuencial: una sola vez
                p0 = t.pages[0]
                paginas = [(p.dataoffsets, p.databytecounts) for p in t.pages]
                np.savez(indice, off=np.array([a for a, _ in paginas]),
                         cnt=np.array([b for _, b in paginas]), forma=p0.shape)
        z = np.load(indice)
        self.off, self.cnt, (self.alto, self.ancho) = z["off"], z["cnt"], z["forma"]
        self._local, self._ex = threading.local(), ThreadPoolExecutor(hilos)

    def __len__(self):
        return len(self.off)

    def frame(self, i):
        if not hasattr(self._local, "f"):
            self._local.f = open(self.ruta, "rb")
        partes = []
        for o, c in zip(self.off[i], self.cnt[i]):
            self._local.f.seek(int(o))
            partes.append(imagecodecs.zstd_decode(self._local.f.read(int(c))))
        return np.frombuffer(b"".join(partes), np.uint16).reshape(self.alto, self.ancho)

    def bloque(self, indices):
        return list(self._ex.map(self.frame, indices))


def abrir(carpeta, camara, cache):
    return Video(Path(carpeta) / "TiffTest" / f"Camera{camara}" / f"Camera{camara}_concat.tif", cache)
