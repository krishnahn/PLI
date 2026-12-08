from pathlib import Path

import cv2
import numpy as np


class FrontBackClassifier:
    """
    ONNX Runtime classifier interface.

    Expected output:
      either two class scores/probabilities:
        [front, back]
      or a compatible single output tensor.

    If the model does not exist yet, the class reports that the
    model is unavailable instead of pretending a result.
    """

    def __init__(
        self,
        model_path,
        input_size=224,
        class_names=("front", "back"),
        confidence_threshold=0.80,
    ):
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.class_names = list(class_names)
        self.confidence_threshold = confidence_threshold
        self.session = None
        self.input_name = None

        if self.model_path.exists():
            try:
                import onnxruntime as ort

                self.session = ort.InferenceSession(
                    str(self.model_path),
                    providers=["CPUExecutionProvider"],
                )

                self.input_name = (
                    self.session.get_inputs()[0].name
                )

            except Exception as exc:
                print(
                    "[MODEL] Could not load ONNX model:",
                    exc,
                )

    def available(self):
        return self.session is not None

    def preprocess(self, image):
        image = cv2.resize(
            image,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_AREA,
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        image = image.astype(np.float32) / 255.0

        image = np.transpose(
            image,
            (2, 0, 1),
        )

        return np.expand_dims(
            image,
            axis=0,
        )

    def predict(self, image):
        if not self.available():
            return {
                "label": "model_not_available",
                "confidence": 0.0,
                "scores": None,
            }

        tensor = self.preprocess(image)

        outputs = self.session.run(
            None,
            {
                self.input_name: tensor
            },
        )

        scores = np.asarray(
            outputs[0]
        ).reshape(-1)

        if len(scores) != len(self.class_names):
            return {
                "label": "invalid_model_output",
                "confidence": 0.0,
                "scores": scores.tolist(),
            }

        # If outputs are logits, softmax them.
        exp_scores = np.exp(
            scores - np.max(scores)
        )
        probs = exp_scores / np.sum(exp_scores)

        idx = int(np.argmax(probs))
        confidence = float(probs[idx])

        label = self.class_names[idx]

        if confidence < self.confidence_threshold:
            label = "uncertain"

        return {
            "label": label,
            "confidence": confidence,
            "scores": probs.tolist(),
        }
