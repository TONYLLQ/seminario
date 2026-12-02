"""Punto de entrada para la inspección de botellas con YOLO."""

import argparse
import importlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "model"
RUNS = ROOT / "runs"
DATASETS = {
    "detect": ROOT / "data" / "dataset_cvat_v2" / "data.yaml",
    "classify": ROOT / "data" / "dataset_cls_recortes",
}
TASKS = ("detect", "classify", "segment", "pose", "obb")
SOURCES = {
    "imagen": "predecir_imagen",
    "carpeta": "predecir_carpeta",
    "video": "predecir_video",
    "camara": "predecir_camara",
    "stream": "predecir_stream",
}

if not __package__:
    sys.path.insert(0, str(ROOT))


def diagnosticar():
    print(f"Proyecto: {ROOT}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    ok = True
    for nombre in ("torch", "ultralytics", "matplotlib"):
        try:
            modulo = importlib.import_module(nombre)
            print(f"{nombre}: {modulo.__version__}")
            if nombre == "torch":
                disponible = modulo.cuda.is_available()
                print(f"PyTorch CUDA: {'disponible' if disponible else 'no disponible'}")
        except (ImportError, OSError) as error:
            print(f"{nombre}: {error}")
            ok = False

    deteccion = DATASETS["detect"]
    clasificacion = DATASETS["classify"]
    conjuntos = {
        "detect": [deteccion, *(deteccion.parent / "images" / s for s in ("train", "val", "test"))],
        "classify": [clasificacion / s for s in ("train", "val", "test")],
    }
    for tarea, rutas in conjuntos.items():
        faltantes = [ruta for ruta in rutas if not ruta.exists()]
        print(f"Dataset {tarea}: {DATASETS[tarea]}")
        for ruta in faltantes:
            print(f"  Falta: {ruta}")
        ok = ok and not faltantes

    pesos = sorted(MODELS.rglob("*.pt"))
    print(f"Pesos .pt en {MODELS}: {len(pesos)}")
    return 0 if ok else 1


def elegir_dataset(tarea, ruta):
    if ruta is None:
        ruta = DATASETS.get(tarea)
    if ruta is None:
        raise ValueError(f"La tarea {tarea} requiere --datos.")
    ruta = ruta.expanduser().resolve()
    if tarea == "classify":
        if not ruta.is_dir():
            raise NotADirectoryError(f"No se encontró el directorio de clasificación: {ruta}")
    elif ruta.suffix.lower() not in (".yaml", ".yml") or not ruta.is_file():
        raise FileNotFoundError(f"No se encontró un archivo YAML de datos válido: {ruta}")
    return ruta


def dispositivo(valor):
    if valor != "auto":
        return valor

    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def entrenar(args):
    datos = elegir_dataset(args.tarea, args.datos)
    if not args.nombre or Path(args.nombre).name != args.nombre or args.nombre == "..":
        raise ValueError("--nombre debe ser un nombre de carpeta, sin rutas.")

    from scripts.training.YOLOTrainer import YOLOTrainer

    trainer = YOLOTrainer(
        dataset=datos,
        task=args.tarea,
        size=args.tamano,
        weights=args.pesos,
        project=MODELS,
        name=args.nombre,
        device=dispositivo(args.dispositivo),
    )
    trainer.entrenar(
        epochs=args.epocas, imgsz=args.imgsz, batch=args.batch, workers=args.workers
    )


def cargar_predictor(args, salida):
    pesos = args.pesos.expanduser().resolve()
    if not pesos.is_file():
        raise FileNotFoundError(f"No se encontraron los pesos: {pesos}")

    from scripts.prediction.YOLOPredictor import YOLOPredictor

    return YOLOPredictor(
        weights=pesos,
        device=dispositivo(args.dispositivo),
        imgsz=args.imgsz,
        project=salida,
        name=args.nombre,
    )


def predecir(args):
    fuente = args.fuente
    if args.tipo == "camara":
        try:
            fuente = int(fuente)
        except ValueError as error:
            raise ValueError("La cámara requiere un índice entero, por ejemplo 0.") from error
        if fuente < 0:
            raise ValueError("El índice de cámara debe ser mayor o igual que cero.")

    predictor = cargar_predictor(args, RUNS / "prediction")
    metodo = getattr(predictor, SOURCES[args.tipo])
    resultados = metodo(fuente, save=args.guardar, conf=args.confianza)
    for resultado in resultados:
        print(json.dumps(predictor.extraer_resultados(resultado), ensure_ascii=False))


def evaluar(args):
    predictor = cargar_predictor(args, RUNS / "evaluation")
    datos = elegir_dataset(predictor.task, args.datos)
    metricas = predictor.model.val(
        data=str(datos),
        split=args.particion,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=predictor.device,
        project=str(predictor.project),
        name=predictor.name,
    )
    for nombre, valor in metricas.results_dict.items():
        print(f"{nombre}: {valor:.4f}")


def crear_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando")
    comandos.add_parser("diagnostico", help="Revisar el entorno, los datasets y los pesos.")
    train = comandos.add_parser("entrenar", help="Entrenar un modelo YOLO.")
    predict = comandos.add_parser("predecir", help="Ejecutar inferencia con pesos locales.")
    evaluate = comandos.add_parser("evaluar", help="Medir un modelo sobre datos etiquetados.")

    for comando in (train, predict, evaluate):
        comando.add_argument("--dispositivo", default="auto", help="auto, cpu o índice de GPU.")
        comando.add_argument("--imgsz", type=int, default=640)
        comando.add_argument("--nombre", default="botellas")
        comando.add_argument("--pesos", type=Path, required=comando is not train)
    for comando in (train, evaluate):
        comando.add_argument("--datos", type=Path)
        comando.add_argument("--batch", type=int, default=4)
        comando.add_argument("--workers", type=int, default=0)

    train.add_argument("--tarea", choices=TASKS, default="detect")
    train.add_argument("--tamano", choices=("n", "s", "m", "l", "x"), default="n")
    train.add_argument("--epocas", type=int, default=100)
    train.set_defaults(accion=entrenar)

    predict.add_argument("tipo", choices=SOURCES)
    predict.add_argument("fuente", help="Ruta, índice de cámara o URL de la transmisión.")
    predict.add_argument("--confianza", type=float, default=0.50)
    predict.add_argument("--guardar", action="store_true", help="Guardar las imágenes o vídeos procesados.")
    predict.set_defaults(accion=predecir)

    evaluate.add_argument("--particion", choices=("val", "test"), default="test")
    evaluate.set_defaults(accion=evaluar)
    return parser


def main(argv=None):
    parser = crear_parser()
    args = parser.parse_args(argv)
    try:
        if args.comando in (None, "diagnostico"):
            return diagnosticar()
        args.accion(args)
    except KeyboardInterrupt:
        print("Operación interrumpida.", file=sys.stderr)
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Error en {args.comando}: {error}", file=sys.stderr)
        if isinstance(error, ImportError):
            print("Ejecuta el comando diagnostico para revisar el entorno.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
