# Inspección de botellas con YOLO

El proyecto localiza botellas y reconoce cinco estados en imágenes. Permite entrenar un **detector** sobre fotos completas o un **clasificador** sobre recortes de una botella. [`scripts/main.py`](scripts/main.py) reúne los comandos de diagnóstico, entrenamiento, predicción y evaluación.

## Datos

- **Detección** — [`data/dataset_cvat_v2/`](data/dataset_cvat_v2/) contiene 377 fotos completas y 593 cajas anotadas en CVAT. Cada fila de una etiqueta YOLO contiene el ID de clase y las cuatro coordenadas normalizadas de la caja: centro X, centro Y, ancho y alto. [`data.yaml`](data/dataset_cvat_v2/data.yaml) define las clases y particiones. También se incluye `data/dataset_cvat_v2.zip`, el archivo original.
- **Clasificación** — [`data/dataset_cls_recortes/`](data/dataset_cls_recortes/) contiene 593 imágenes recortadas de las cajas anotadas. Cada recorte está en una carpeta según su clase y conserva la partición de su foto de origen.

| Partición | Fotos completas | Cajas o recortes |
|---|---:|---:|
| Entrenamiento (`train`) | 255 | 418 |
| Validación (`val`) | 83 | 117 |
| Prueba (`test`) | 39 | 58 |
| **Total** | **377** | **593** |

| Clase | Estado | Total de cajas o recortes |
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
# Detector sobre fotos completas
.\venv\Scripts\python.exe -m scripts.main entrenar --tarea detect --epocas 100 --batch 4 --dispositivo auto --nombre detector

# Clasificador sobre recortes
.\venv\Scripts\python.exe -m scripts.main entrenar --tarea classify --epocas 100 --batch 4 --dispositivo auto --nombre clasificador
```

Para comprobar el arranque, cambia `--epocas 100` por `--epocas 1`. Los pesos base de YOLOv8 se guardan en `model/`. Cada ejecución guarda `best.pt` y `last.pt` en `model/<nombre>/weights/`. Si ya existe una ejecución con ese nombre, Ultralytics crea una carpeta con sufijo numérico. Usa la ruta que muestra la consola al finalizar.

## Validación y prueba

```powershell
# Validar el detector
.\venv\Scripts\python.exe -m scripts.main evaluar --pesos model/detector/weights/best.pt --particion val

# Validar el clasificador
.\venv\Scripts\python.exe -m scripts.main evaluar --pesos model/clasificador/weights/best.pt --particion val
```

Usa `--particion test` para medir el modelo sobre la partición de prueba. El comando detecta la tarea a partir del peso y evalúa el dataset correspondiente. En detección reporta métricas como precisión, recall y mAP; en clasificación reporta exactitud top-1 y top-5.

Para predecir sobre una foto, usa el peso del detector y sustituye `ruta/a/foto.jpg` por tu archivo. El clasificador espera un recorte.

```powershell
.\venv\Scripts\python.exe -m scripts.main predecir imagen ruta/a/foto.jpg --pesos model/detector/weights/best.pt --guardar
```
