
from pathlib import Path

import torch
from ultralytics import YOLO


class YOLOTrainer:
    """
    Clase responsable exclusivamente del entrenamiento
    de modelos de visión artificial YOLO.
    """

    TASKS = {
        "detect": "",
        "classify": "-cls",
        "segment": "-seg",
        "pose": "-pose",
        "obb": "-obb"
    }

    SIZES = ("n", "s", "m", "l", "x")

    def __init__(
        self,
        dataset,
        task="detect",
        size="n",
        version="yolov8",
        weights=None,
        project=Path(__file__).resolve().parents[2] / "model",
        name="experiment",
        device=0
    ):

        # Validar tarea
        if task not in self.TASKS:
            raise ValueError(
                f"Tarea inválida: {task}. "
                f"Opciones: {list(self.TASKS)}"
            )

        # Validar tamaño
        if size not in self.SIZES:
            raise ValueError(
                f"Tamaño inválido: {size}"
            )

        # Configuración general
        self.dataset = Path(dataset).expanduser().resolve()
        self.project = Path(project).expanduser().resolve()

        self.task = task
        self.size = size
        self.version = version
        self.name = name
        self.device = device

        # Modelo preentrenado
        self.weights = weights or self.project / f"{version}{size}{self.TASKS[task]}.pt"

        # Estado del entrenamiento
        self.model = None
        self.results = None
        self.save_dir = None
        self.best_model = None
        self.last_model = None

        self.project.mkdir(
            parents=True,
            exist_ok=True
        )

    # ==========================================
    # 1. VERIFICAR HARDWARE
    # ==========================================

    def verificar_hardware(self):

        if str(self.device).lower() == "cpu":
            print("Dispositivo: CPU")
            return

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA no disponible"
            )

        gpu_id = int(self.device)

        if not 0 <= gpu_id < torch.cuda.device_count():
            raise ValueError(
                "Índice de GPU inválido"
            )

        gpu = torch.cuda.get_device_properties(gpu_id)

        print("\n" + "=" * 50)
        print("INFORMACIÓN DE HARDWARE")
        print("=" * 50)

        print(f"GPU: {gpu.name}")
        print(f"CUDA: {torch.version.cuda}")
        print(f"PyTorch: {torch.__version__}")
        print(
            f"VRAM: {gpu.total_memory / 1024**3:.2f} GB"
        )

    # ==========================================
    # 2. VALIDAR DATASET
    # ==========================================

    def validar_dataset(self):

        if not self.dataset.exists():
            raise FileNotFoundError(
                f"Dataset no encontrado: {self.dataset}"
            )

        if self.task == "classify":

            if not self.dataset.is_dir():
                raise ValueError(
                    "Clasificación requiere un directorio"
                )

            for carpeta in ("train", "val"):

                if not (self.dataset / carpeta).is_dir():
                    raise ValueError(
                        f"No existe la carpeta {carpeta}"
                    )

        else:

            if not self.dataset.is_file():
                raise ValueError(
                    "Se requiere un archivo YAML"
                )

            if self.dataset.suffix.lower() not in (
                ".yaml", ".yml"
            ):
                raise ValueError(
                    "Formato de dataset inválido"
                )

        print(f"Dataset: {self.dataset}")

    # ==========================================
    # 3. CARGAR MODELO
    # ==========================================

    def cargar_modelo(self):

        self.model = YOLO(str(self.weights))

        if self.model.task != self.task:
            raise ValueError(
                f"El modelo corresponde a {self.model.task}, "
                f"pero se solicitó {self.task}"
            )

        print(f"Modelo: {self.weights}")
        print(f"Tarea: {self.task}")

        return self.model

    # ==========================================
    # 4. ENTRENAR MODELO
    # ==========================================

    def entrenar(
        self,
        epochs=100,
        imgsz=640,
        batch=16,
        workers=4,
        patience=20,
        optimizer="AdamW",
        lr0=0.001,
        seed=42,
        amp=True,
        plots=True,
        **kwargs
    ):

        self.verificar_hardware()
        self.validar_dataset()
        self.cargar_modelo()

        parametros = {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "workers": workers,
            "patience": patience,
            "optimizer": optimizer,
            "lr0": lr0,
            "seed": seed,
            "amp": amp,
            "plots": plots,
            **kwargs
        }

        parametros.update({
            "data": str(self.dataset),
            "device": self.device,
            "project": str(self.project),
            "name": self.name,
            "save": True,
            "exist_ok": False
        })

        print("\n" + "=" * 50)
        print("CONFIGURACIÓN DEL ENTRENAMIENTO")
        print("=" * 50)

        for clave, valor in parametros.items():
            print(f"{clave}: {valor}")

        # Ejecutar entrenamiento
        self.results = self.model.train(**parametros)

        # Recuperar rutas reales
        self.save_dir = Path(
            self.model.trainer.save_dir
        )

        self.best_model = self.save_dir / "weights/best.pt"
        self.last_model = self.save_dir / "weights/last.pt"

        print("\n" + "=" * 50)
        print("ENTRENAMIENTO FINALIZADO")
        print("=" * 50)

        print(f"Resultados: {self.save_dir}")
        print(f"Mejor modelo: {self.best_model}")
        print(f"Último modelo: {self.last_model}")

        return self.results

    # ==========================================
    # 5. OBTENER RUTAS DEL ENTRENAMIENTO
    # ==========================================

    def obtener_resultados(self):

        if self.save_dir is None:
            raise RuntimeError(
                "No se ha realizado el entrenamiento"
            )

        return {
            "save_dir": self.save_dir,
            "best_model": self.best_model,
            "last_model": self.last_model,
            "results_csv": self.save_dir / "results.csv"
        }
