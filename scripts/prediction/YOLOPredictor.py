
from pathlib import Path

import torch
from ultralytics import YOLO


class YOLOPredictor:
    """
    Clase responsable exclusivamente de la inferencia
    de modelos de visión artificial YOLO.
    """

    TASKS = (
        "detect",
        "classify",
        "segment",
        "pose",
        "obb"
    )

    def __init__(
        self,
        weights,
        task=None,
        device=0,
        conf=0.50,
        iou=0.45,
        imgsz=640,
        project="runs/prediction",
        name="experiment"
    ):

        self.weights = Path(weights).expanduser().resolve()
        self.project = Path(project).expanduser().resolve()

        self.task = task
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.name = name

        self.model = None

        self.project.mkdir(
            parents=True,
            exist_ok=True
        )

        self.verificar_hardware()
        self.cargar_modelo()

    # ==========================================
    # 1. VERIFICAR HARDWARE
    # ==========================================

    def verificar_hardware(self):

        if str(self.device).lower() == "cpu":
            print("Dispositivo: CPU")
            return

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA no disponible")

        gpu_id = int(self.device)

        if not 0 <= gpu_id < torch.cuda.device_count():
            raise ValueError("Índice de GPU inválido")

        gpu = torch.cuda.get_device_properties(gpu_id)

        print("\n" + "=" * 50)
        print("INFORMACIÓN DE HARDWARE")
        print("=" * 50)

        print(f"GPU: {gpu.name}")
        print(f"CUDA: {torch.version.cuda}")
        print(f"VRAM: {gpu.total_memory / 1024**3:.2f} GB")

    # ==========================================
    # 2. CARGAR MODELO
    # ==========================================

    def cargar_modelo(self):

        if not self.weights.is_file():
            raise FileNotFoundError(
                f"Modelo no encontrado: {self.weights}"
            )

        self.model = YOLO(str(self.weights))

        if self.task is None:
            self.task = self.model.task

        if self.task not in self.TASKS:
            raise ValueError(
                f"Tarea no soportada: {self.task}"
            )

        if self.model.task != self.task:
            raise ValueError(
                f"El modelo corresponde a {self.model.task}, "
                f"pero se solicitó {self.task}"
            )

        print("\n" + "=" * 50)
        print("MODELO CARGADO")
        print("=" * 50)

        print(f"Modelo: {self.weights}")
        print(f"Tarea: {self.task}")
        print(f"Clases: {self.model.names}")

        return self.model

    # ==========================================
    # MÉTODO INTERNO DE INFERENCIA
    # ==========================================

    def _predecir(
        self,
        source,
        stream=False,
        save=False,
        **kwargs
    ):

        parametros = {
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "project": str(self.project),
            "name": self.name,
            "verbose": False,
            **kwargs
        }

        parametros.update({
            "source": source,
            "device": self.device,
            "stream": stream,
            "save": save,
            "show": False
        })

        return self.model.predict(**parametros)

    # ==========================================
    # 3. PREDICCIÓN SOBRE IMAGEN
    # ==========================================

    def predecir_imagen(
        self,
        imagen,
        save=False,
        **kwargs
    ):

        imagen = Path(imagen).expanduser().resolve()

        if not imagen.is_file():
            raise FileNotFoundError(imagen)

        return self._predecir(
            source=str(imagen),
            stream=False,
            save=save,
            **kwargs
        )

    # ==========================================
    # 4. PREDICCIÓN SOBRE CARPETA
    # ==========================================

    def predecir_carpeta(
        self,
        carpeta,
        save=False,
        **kwargs
    ):

        carpeta = Path(carpeta).expanduser().resolve()

        if not carpeta.is_dir():
            raise NotADirectoryError(carpeta)

        return self._predecir(
            source=str(carpeta),
            stream=True,
            save=save,
            **kwargs
        )

    # ==========================================
    # 5. PREDICCIÓN SOBRE VIDEO
    # ==========================================

    def predecir_video(
        self,
        video,
        save=False,
        **kwargs
    ):

        video = Path(video).expanduser().resolve()

        if not video.is_file():
            raise FileNotFoundError(video)

        return self._predecir(
            source=str(video),
            stream=True,
            save=save,
            **kwargs
        )

    # ==========================================
    # 6. PREDICCIÓN MEDIANTE CÁMARA
    # ==========================================

    def predecir_camara(
        self,
        camera_id=0,
        save=False,
        **kwargs
    ):

        return self._predecir(
            source=camera_id,
            stream=True,
            save=save,
            **kwargs
        )

    # ==========================================
    # 7. PREDICCIÓN MEDIANTE STREAM
    # ==========================================

    def predecir_stream(
        self,
        url,
        save=False,
        **kwargs
    ):

        return self._predecir(
            source=url,
            stream=True,
            save=save,
            **kwargs
        )

    # ==========================================
    # 8. EXTRAER RESULTADOS
    # ==========================================

    def extraer_resultados(self, resultado):

        resultado = resultado.cpu()

        salida = {
            "archivo": str(resultado.path),
            "tarea": self.task,
            "dimensiones": list(resultado.orig_shape),
            "tiempos_ms": resultado.speed,
            "predicciones": []
        }

        # --------------------------------------
        # CLASIFICACIÓN
        # --------------------------------------

        if resultado.probs is not None:

            for class_id in resultado.probs.top5:

                salida["predicciones"].append({
                    "class_id": int(class_id),
                    "clase": resultado.names[class_id],
                    "confianza": float(
                        resultado.probs.data[class_id]
                    )
                })

            return salida

        # --------------------------------------
        # DETECCIÓN ORIENTADA
        # --------------------------------------

        if resultado.obb is not None:

            for caja in resultado.obb:

                class_id = int(caja.cls.item())

                salida["predicciones"].append({
                    "class_id": class_id,
                    "clase": resultado.names[class_id],
                    "confianza": float(caja.conf.item()),
                    "vertices": caja.xyxyxyxy[0].tolist(),
                    "xywhr": caja.xywhr[0].tolist()
                })

            return salida

        # --------------------------------------
        # DETECCIÓN, SEGMENTACIÓN Y POSE
        # --------------------------------------

        if resultado.boxes is not None:

            for i, caja in enumerate(resultado.boxes):

                class_id = int(caja.cls.item())

                objeto = {
                    "class_id": class_id,
                    "clase": resultado.names[class_id],
                    "confianza": float(caja.conf.item()),
                    "bbox": caja.xyxy[0].tolist(),
                    "bbox_normalizada": caja.xyxyn[0].tolist()
                }

                # Segmentación
                if resultado.masks is not None:

                    objeto["poligono"] = (
                        resultado.masks.xy[i].tolist()
                    )

                # Estimación de poses
                if resultado.keypoints is not None:

                    objeto["keypoints"] = (
                        resultado.keypoints.data[i].tolist()
                    )

                salida["predicciones"].append(objeto)

        return salida
