import numpy as np
import cv2

from .clip_model_loader import ClipModelLoader


class ImageEncoder:
    def __init__(self, model_loader: ClipModelLoader, input_size=(224, 224)):
        self.model = model_loader
        self.input_size = input_size
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        self.std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        img = cv2.resize(img, self.input_size)
        img = img[:, :, ::-1]
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        return img

    def _dummy_text_inputs(self, batch_size: int):
        return {
            self.model.inputs["ids"]: np.zeros((batch_size, 77), dtype=np.int64),
            self.model.inputs["mask"]: np.zeros((batch_size, 77), dtype=np.int64),
        }

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        batch = np.stack([self._preprocess(i) for i in images])
        batch_size = batch.shape[0]

        inputs = {
            self.model.inputs["pixel"]: batch,
        }

        # ДОБАВЛЯЕМ dummy text inputs
        inputs.update(self._dummy_text_inputs(batch_size))

        out = self.model.session.run(
            [self.model.outputs["image"]],
            inputs,
        )[0]
        self.model.profiler.finish(self.model.session)

        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms
