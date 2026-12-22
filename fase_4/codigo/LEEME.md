# Fase 4: clasificación de los TIFF

Scripts en Python para clasificar cada píxel de la colada como escoria o fase oscura (candidata a blíster), con diez métodos.

**No incluye datos.** Las grabaciones, los frames, las etiquetas y los resultados son internos de RS2M/BHP y no se publican aquí.

## Requisitos
Una GPU NVIDIA, el `requirements.txt` del repositorio y además:

```
pip install scipy scikit-image scikit-learn imagecodecs
```

## Orden de ejecución
`<grabación>` es la carpeta que contiene `TiffTest/CameraN/CameraN_concat.tif`. `<trabajo>` y `<resultados>` son carpetas locales que deben existir.

| Paso | Comando | Qué hace |
|---|---|---|
| 0 | `python revisar_repetidos.py <grabación> <trabajo>` | Busca frames duplicados |
| 1 | `python referencia.py <grabación> <trabajo>` | Calcula cómo se ve la colada normalmente, estabiliza y descarta frames obstruidos |
| 3 | `python entrenar_evaluar.py <grabación> <trabajo> <resultados>` | Entrena Random Forest y SVM, y compara los métodos |
| 4 | `python clasificar_todo.py <grabación> <trabajo>` | Aplica los diez métodos a todos los frames |
| 5 | `python extraer_frames.py <grabación> <trabajo> <resultados> <salida>` | Agrupa las detecciones en eventos y extrae frames |

`metodos.py` (paso 2) contiene los métodos y `lector_tiff.py` lee los TIFF: los usan los demás scripts.

El paso 3 necesita etiquetas manuales que no están en el repositorio: `<trabajo>/trazos.json` (formato en `entrenar_evaluar.py`), y `muestra_ciega.json` y `etiquetas_ciegas.json` en `<resultados>`.

## Límites
- El umbral relativo (`UMBRAL_REL = 0.65`) es un valor de partida. Hay que calibrarlo para cada filtro y exposición.
- Las etiquetas usadas para comparar los métodos son preliminares y falta que las revise un especialista.
