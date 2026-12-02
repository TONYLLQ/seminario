
import numpy as np
import matplotlib.pyplot as plt


class EvaluacionModeloYOLO:

    def __init__(self, tp=90, fp=10, fn=20):
        self.tp = tp
        self.fp = fp
        self.fn = fn

    # ==========================================
    # MÉTODO 1: PRECISION
    # ==========================================

    def precision(self):

        tp, fp = self.tp, self.fp

        resultado = tp / (tp + fp) if tp + fp else 0

        print("PRECISION")
        print(f"Fórmula: {tp} / ({tp} + {fp})")
        print(f"Resultado: {resultado:.2%}")

        plt.figure(figsize=(8, 4))

        plt.bar(
            ["Detecciones correctas", "Falsas detecciones"],
            [tp, fp],
            color=["seagreen", "tomato"]
        )

        plt.title(f"Precision = {resultado:.2%}")
        plt.ylabel("Cantidad de detecciones")
        plt.show()

        return resultado

    # ==========================================
    # MÉTODO 2: RECALL
    # ==========================================

    def recall(self):

        tp, fn = self.tp, self.fn

        resultado = tp / (tp + fn) if tp + fn else 0

        print("RECALL")
        print(f"Fórmula: {tp} / ({tp} + {fn})")
        print(f"Resultado: {resultado:.2%}")

        plt.figure(figsize=(8, 4))

        plt.bar(
            ["Defectos detectados", "Defectos omitidos"],
            [tp, fn],
            color=["seagreen", "tomato"]
        )

        plt.title(f"Recall = {resultado:.2%}")
        plt.ylabel("Cantidad de defectos")
        plt.show()

        return resultado

    # ==========================================
    # MÉTODO 3: F1-SCORE
    # ==========================================

    def f1_score(self):

        tp, fp, fn = self.tp, self.fp, self.fn

        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0

        f1 = 2 * p * r / (p + r) if p + r else 0

        print("F1-SCORE")
        print(f"Precision: {p:.2%}")
        print(f"Recall: {r:.2%}")
        print(f"F1-score: {f1:.2%}")

        plt.figure(figsize=(8, 4))

        plt.bar(
            ["Precision", "Recall", "F1-score"],
            [p, r, f1],
            color=["steelblue", "seagreen", "orange"]
        )

        plt.ylim(0, 1)
        plt.title("Comparación de métricas")
        plt.ylabel("Puntuación")
        plt.show()

        return f1

    # ==========================================
    # MÉTODO 4: INTERSECTION OVER UNION
    # ==========================================

    def iou(
        self,
        caja_real=(1, 1, 5, 5),
        caja_predicha=(2, 2, 6, 6)
    ):

        # Formato: x1, y1, x2, y2

        x1 = max(caja_real[0], caja_predicha[0])
        y1 = max(caja_real[1], caja_predicha[1])
        x2 = min(caja_real[2], caja_predicha[2])
        y2 = min(caja_real[3], caja_predicha[3])

        interseccion = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        )

        area_real = (
            (caja_real[2] - caja_real[0]) *
            (caja_real[3] - caja_real[1])
        )

        area_predicha = (
            (caja_predicha[2] - caja_predicha[0]) *
            (caja_predicha[3] - caja_predicha[1])
        )

        union = area_real + area_predicha - interseccion

        resultado = interseccion / union if union else 0

        print("INTERSECTION OVER UNION")
        print(f"Área de intersección: {interseccion}")
        print(f"Área de unión: {union}")
        print(f"IoU: {resultado:.2%}")

        fig, ax = plt.subplots(figsize=(7, 6))

        for caja, color, etiqueta in [
            (caja_real, "green", "Caja real"),
            (caja_predicha, "red", "Caja predicha")
        ]:

            rectangulo = plt.Rectangle(
                (caja[0], caja[1]),
                caja[2] - caja[0],
                caja[3] - caja[1],
                edgecolor=color,
                facecolor=color,
                alpha=0.25,
                linewidth=3,
                label=etiqueta
            )

            ax.add_patch(rectangulo)

        ax.autoscale()
        ax.set_aspect("equal")
        ax.legend()
        ax.grid(alpha=0.3)

        plt.title(f"IoU = {resultado:.2%}")
        plt.show()

        return resultado

    # ==========================================
    # MÉTODO 5: MEAN AVERAGE PRECISION
    # ==========================================

    def map_score(self, ap_clases=None):

        if ap_clases is None:

            # Valores simulados para fines educativos
            ap_clases = {
                "Botella correcta": 0.95,
                "Defecto de tapa": 0.90,
                "Defecto de etiqueta": 0.85,
                "Defecto de envase": 0.82
            }

        if not ap_clases:
            raise ValueError("Se requiere al menos una clase")

        resultado = np.mean(list(ap_clases.values()))

        print("MEAN AVERAGE PRECISION")

        for clase, ap in ap_clases.items():
            print(f"{clase}: {ap:.2%}")

        print(f"mAP: {resultado:.2%}")

        plt.figure(figsize=(10, 5))

        plt.bar(
            list(ap_clases.keys()),
            list(ap_clases.values()),
            color="steelblue"
        )

        plt.axhline(
            resultado,
            color="red",
            linestyle="--",
            label=f"mAP = {resultado:.2%}"
        )

        plt.ylim(0, 1)
        plt.ylabel("Average Precision")
        plt.title("Average Precision por clase")
        plt.xticks(rotation=15)
        plt.legend()
        plt.tight_layout()
        plt.show()

        return resultado
