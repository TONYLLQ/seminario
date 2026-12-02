# Inspección de botellas con YOLO

El proyecto usa YOLO para localizar botellas y reconocer su estado. El detector entrena y evalúa directamente sobre las fotos completas y sus cajas anotadas en CVAT, sin generar recortes. [`scripts/main.py`](scripts/main.py) reúne los comandos de diagnóstico, entrenamiento, predicción y evaluación.

## Datos

- **Detección** — [`data/dataset_cvat_v2/`](data/dataset_cvat_v2/) contiene 377 fotos completas y 593 cajas anotadas en CVAT. Cada fila de una etiqueta YOLO contiene el ID de clase y las cuatro coordenadas normalizadas de la caja: centro X, centro Y, ancho y alto. [`data.yaml`](data/dataset_cvat_v2/data.yaml) define las clases y particiones.

| Partición | Fotos completas | Cajas anotadas |
|---|---:|---:|
| Entrenamiento (`train`) | 255 | 418 |
| Validación (`val`) | 83 | 117 |
| Prueba (`test`) | 39 | 58 |
| **Total** | **377** | **593** |

| Clase | Estado | Total de cajas |
|---|---|---:|
| `Perfect_bottle` | Botella correcta | 189 |
| `empty_bottle` | Botella vacía | 114 |
| `no_cap` | Sin tapa | 109 |
| `no_label` | Sin etiqueta | 95 |
| `crooked_cap` | Tapa torcida | 86 |

## Instalación

Ejecuta los comandos de PowerShell desde la raíz del proyecto. Si aún no tienes un entorno virtual, créalo con `python -m venv venv`. Instala primero `torch` y `torchvision` en ese entorno. Elige CPU o la versión de CUDA compatible con la GPU NVIDIA y su controlador. [Selector oficial de PyTorch](https://pytorch.org/get-started/locally/)

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m scripts.main diagnostico
```

`--dispositivo auto` usa la primera GPU si PyTorch detecta CUDA y la CPU en caso contrario. Usa `--dispositivo cpu` para forzar la CPU o `--dispositivo 0` para seleccionar la primera GPU.

## Entrenamiento

```powershell
.\venv\Scripts\python.exe -m scripts.main entrenar --tarea detect --epocas 100 --batch 4 --dispositivo auto --nombre detector
```

Para comprobar el arranque, cambia `--epocas 100` por `--epocas 1`. Los pesos base de YOLOv8 se guardan en `model/`. Cada ejecución guarda `best.pt` y `last.pt` en `model/<nombre>/weights/`. Si ya existe una ejecución con ese nombre, Ultralytics crea una carpeta con sufijo numérico. Usa la ruta que muestra la consola al finalizar.

## Validación y prueba

```powershell
.\venv\Scripts\python.exe -m scripts.main evaluar --pesos model/detector/weights/best.pt --particion val
```

Usa `--particion test` para medir el detector sobre la partición de prueba. El comando reporta métricas como precisión, recall y mAP.

Para predecir sobre una foto completa, sustituye `ruta/a/foto.jpg` por tu archivo.

```powershell
.\venv\Scripts\python.exe -m scripts.main predecir imagen ruta/a/foto.jpg --pesos model/detector/weights/best.pt --guardar
```
