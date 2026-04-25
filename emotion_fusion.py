"""
MindSculpt - Real-time Emotional Sculpting App
Emotion fusion model with graceful fallbacks when ML dependencies are absent.
"""

from typing import Dict

from bootstrap import ensure_user_site_on_path

ensure_user_site_on_path()

import numpy as np

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

try:
    import onnxruntime as ort

    ONNX_AVAILABLE = True
except ImportError:
    ort = None
    ONNX_AVAILABLE = False


if TORCH_AVAILABLE:

    class EmotionFusionModel(nn.Module):
        """Tiny MLP for optional local emotion inference."""

        def __init__(self, input_dim: int = 18, hidden_dim: int = 32):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 4),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.network(x)

else:

    class EmotionFusionModel:
        """Placeholder model used when torch is unavailable."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is not installed.")


class EmotionFusion:
    """Fuse gesture and audio features into an emotional state."""

    def __init__(self, model_path: str = "emotion_fusion.onnx"):
        self.model_path = model_path
        self.onnx_model = None
        self.torch_model = None
        self.use_fallback = False
        self._initialize()

    def _initialize(self):
        if not ONNX_AVAILABLE or not TORCH_AVAILABLE:
            print("PyTorch/ONNX not available, using simple fallback model")
            self.use_fallback = True
            return

        try:
            self.onnx_model = ort.InferenceSession(
                self.model_path,
                providers=["CPUExecutionProvider"],
            )
            print(f"Loaded ONNX model from {self.model_path}")
        except Exception as e:
            print(f"ONNX model not found, creating new one: {e}")
            self._create_and_save_model()

    def _create_and_save_model(self):
        if not TORCH_AVAILABLE or not ONNX_AVAILABLE:
            self.use_fallback = True
            return

        self.torch_model = EmotionFusionModel(input_dim=18, hidden_dim=32)
        self.torch_model.eval()
        dummy_input = torch.zeros(1, 18)

        try:
            torch.onnx.export(
                self.torch_model,
                dummy_input,
                self.model_path,
                input_names=["features"],
                output_names=["emotions"],
                dynamic_axes={"features": {0: "batch_size"}, "emotions": {0: "batch_size"}},
            )
            self.onnx_model = ort.InferenceSession(
                self.model_path,
                providers=["CPUExecutionProvider"],
            )
            print(f"Created and saved ONNX model to {self.model_path}")
        except Exception as e:
            print(f"Failed to create ONNX model: {e}")
            self.use_fallback = True

    def predict(self, features: np.ndarray) -> np.ndarray:
        if features.ndim == 1:
            features = features.reshape(1, -1)

        if self.use_fallback:
            return self._fallback_predict(features[0])

        if self.onnx_model is not None:
            try:
                input_name = self.onnx_model.get_inputs()[0].name
                output_name = self.onnx_model.get_outputs()[0].name
                result = self.onnx_model.run(
                    [output_name],
                    {input_name: features.astype(np.float32)},
                )
                return result[0][0]
            except Exception as e:
                print(f"ONNX inference failed: {e}")

        if self.torch_model is not None and TORCH_AVAILABLE:
            try:
                with torch.no_grad():
                    tensor = torch.from_numpy(features.astype(np.float32))
                    output = self.torch_model(tensor)
                    return output.numpy()[0]
            except Exception as e:
                print(f"PyTorch inference failed: {e}")

        return self._fallback_predict(features[0])

    def _fallback_predict(self, features: np.ndarray) -> np.ndarray:
        gesture = features[:4]
        audio = features[4:8]

        agitation = min(1.0, gesture[0] * 0.4 + audio[1] * 0.3 + audio[0] * 0.3)
        openness = min(1.0, gesture[1] * 0.5 + audio[1] * 0.3 + audio[2] * 0.2)
        chaos = min(1.0, gesture[2] * 0.4 + audio[0] * 0.3 + (1 - audio[3]) * 0.3)
        withdrawal = min(1.0, (1 - gesture[1]) * 0.3 + audio[3] * 0.4 + (1 - audio[1]) * 0.3)

        return np.array([agitation, openness, chaos, withdrawal], dtype=np.float32)

    def predict_from_dict(self, gesture_features: Dict[str, float], audio_features: Dict[str, float]) -> Dict[str, float]:
        gesture = np.array(
            [
                gesture_features.get("velocity", 0.0),
                gesture_features.get("openness", 0.5),
                gesture_features.get("jerkiness", 0.0),
                gesture_features.get("symmetry", 1.0),
            ],
            dtype=np.float32,
        )

        audio = np.array(
            [
                audio_features.get("pitch_variance", 0.0),
                audio_features.get("energy", 0.0),
                audio_features.get("speech_rate", 0.0),
                audio_features.get("silence_ratio", 1.0),
            ],
            dtype=np.float32,
        )

        mfccs = audio_features.get("mfccs", np.zeros(10, dtype=np.float32))
        if isinstance(mfccs, list):
            mfccs = np.array(mfccs, dtype=np.float32)
        else:
            mfccs = np.asarray(mfccs, dtype=np.float32)

        if mfccs.shape[0] != 10:
            fixed = np.zeros(10, dtype=np.float32)
            fixed[: min(10, mfccs.shape[0])] = mfccs[:10]
            mfccs = fixed

        features = np.concatenate([gesture, audio, mfccs])
        emotions = self.predict(features)

        return {
            "agitation": float(emotions[0]),
            "openness": float(emotions[1]),
            "chaos": float(emotions[2]),
            "withdrawal": float(emotions[3]),
        }


def create_default_model(model_path: str = "emotion_fusion.onnx"):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to create the default ONNX model.")

    model = EmotionFusionModel(input_dim=18, hidden_dim=32)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    dummy_input = torch.zeros(1, 18)
    torch.onnx.export(
        model,
        dummy_input,
        model_path,
        input_names=["features"],
        output_names=["emotions"],
        dynamic_axes={"features": {0: "batch_size"}, "emotions": {0: "batch_size"}},
    )
    print(f"Created default model: {model_path}")
    return model


if __name__ == "__main__":
    if TORCH_AVAILABLE:
        create_default_model()

    fusion = EmotionFusion()
    gesture = {"velocity": 0.5, "openness": 0.7, "jerkiness": 0.3, "symmetry": 0.9}
    audio = {
        "pitch_variance": 0.4,
        "energy": 0.6,
        "speech_rate": 0.5,
        "silence_ratio": 0.2,
        "mfccs": np.random.randn(10) * 0.1,
    }
    print(f"Emotion prediction: {fusion.predict_from_dict(gesture, audio)}")
