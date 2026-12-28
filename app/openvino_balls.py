"""CPU inference for the exported two-class models on the rectified table."""
import os
import cv2
import numpy as np


class OpenVINOBalls:
    names = {0: "ball", 1: "pocket"}

    def __init__(self, path):
        import openvino as ov

        width = int(path.stem.removeprefix("balls"))
        height = {640: 352, 768: 416, 1024: 544}[width]
        core = ov.Core()
        model = core.read_model(str(path))
        model.reshape([1, 3, height, width])
        self.model = core.compile_model(model, "CPU", {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": min(4, os.cpu_count() or 2),
        })
        self.width, self.height = width, height

    def boxes(self, image, conf, iou):
        h, w = image.shape[:2]
        scale = min(self.width / w, self.height / h)
        rw, rh = round(w * scale), round(h * scale)
        left, top = (self.width - rw) // 2, (self.height - rh) // 2
        padded = cv2.copyMakeBorder(cv2.resize(image, (rw, rh)), top, self.height - rh - top,
                                    left, self.width - rw - left, cv2.BORDER_CONSTANT,
                                    value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True)
        predictions = self.model([blob])[0][0].T
        predictions = predictions[predictions[:, 4:].max(1) > conf]
        scores = predictions[:, 4:].max(1)
        classes = predictions[:, 4:].argmax(1)
        boxes = predictions[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] * .5
        keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), classes.tolist(), conf, iou)
        keep = np.asarray(keep, dtype=int).reshape(-1)
        boxes[:, 2:] += boxes[:, :2]
        boxes -= (left, top, left, top)
        return boxes[keep] / scale, scores[keep], classes[keep]
