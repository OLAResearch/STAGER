"""Image/text encoders for patch retrieval, loaded on demand."""

from __future__ import annotations

import os
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image

PLIP_IMAGE_MEAN = (0.481, 0.457, 0.408)
PLIP_IMAGE_STD = (0.268, 0.261, 0.275)
PLIP_MAX_TEXT_TOKENS = 77
DEFAULT_PLIP_MODEL = "vinid/plip"
DEFAULT_CONCH_MODEL = "hf_hub:MahmoodLab/conch"
RetrievalEncoderName = Literal["plip", "conch"]


class PLIPUnavailableError(RuntimeError):
    """Raised when feature-only PLIP dependencies are unavailable."""


class CONCHUnavailableError(RuntimeError):
    """Raised when feature-only CONCH dependencies are unavailable."""


class RetrievalEncoder(Protocol):
    """Common interface implemented by retrieval vision-language encoders."""

    encoder_name: RetrievalEncoderName
    model_name: str

    def preprocess_image(self, image: Image.Image) -> Any: ...

    def encode_preprocessed_images(
        self, tensors: list[Any]
    ) -> npt.NDArray[np.float32]: ...

    def encode_text(self, text: str) -> npt.NDArray[np.float32]: ...


def _projected_feature_tensor(features: Any) -> Any:
    """Unwrap projected CLIP features returned by Transformers 5.x."""
    pooled_output = getattr(features, "pooler_output", None)
    return features if pooled_output is None else pooled_output


def _tokenize_conch_text(tokenizer: Any, torch_module: Any, text: str) -> Any:
    """Reproduce CONCH tokenization with Transformers 4/5 compatibility."""
    encoded = tokenizer(
        [text],
        max_length=127,
        add_special_tokens=True,
        return_token_type_ids=False,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    return torch_module.nn.functional.pad(
        encoded["input_ids"],
        (0, 1),
        value=tokenizer.pad_token_id,
    )


class PLIPEncoder:
    """Thin wrapper around the Hugging Face PLIP CLIP checkpoint."""

    encoder_name: RetrievalEncoderName = "plip"

    def __init__(self, model_name: str, *, device: str = "cpu") -> None:
        try:
            import torch
            from torchvision import transforms
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise PLIPUnavailableError(
                "Dynamic retrieval requires torch, torchvision, and transformers"
            ) from exc

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise PLIPUnavailableError(
                f"PLIP device {device!r} requested but CUDA is unavailable"
            )

        self.model_name = str(model_name)
        self.device = device
        self._torch = torch
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self._image_preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=PLIP_IMAGE_MEAN, std=PLIP_IMAGE_STD),
            ]
        )

    def preprocess_image(self, image: Image.Image) -> Any:
        """Immediately reduce a source patch to its PLIP input tensor."""
        return self._image_preprocess(image.convert("RGB"))

    def encode_preprocessed_images(
        self, tensors: list[Any]
    ) -> npt.NDArray[np.float32]:
        """Encode a batch of already-resized tensors."""
        if not tensors:
            return np.empty(
                (0, int(self.model.config.projection_dim)), dtype=np.float32
            )
        pixel_values = self._torch.stack(tensors).to(self.device)
        with self._torch.inference_mode():
            features = self.model.get_image_features(pixel_values=pixel_values)
            features = _projected_feature_tensor(features)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return features.detach().float().cpu().numpy()

    def encode_text(self, text: str) -> npt.NDArray[np.float32]:
        """Encode one query with PLIP's native 77-token truncation."""
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            max_length=PLIP_MAX_TEXT_TOKENS,
            padding="max_length",
            truncation=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self._torch.inference_mode():
            features = self.model.get_text_features(**inputs)
            features = _projected_feature_tensor(features)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return features[0].detach().float().cpu().numpy()


class CONCHEncoder:
    """Thin wrapper around the official gated CONCH checkpoint."""

    encoder_name: RetrievalEncoderName = "conch"

    def __init__(
        self,
        model_name: str = DEFAULT_CONCH_MODEL,
        *,
        device: str = "cpu",
    ) -> None:
        try:
            import torch
            from conch.open_clip_custom import (
                create_model_from_pretrained,
                get_tokenizer,
            )
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise CONCHUnavailableError(
                "CONCH retrieval requires torch and the official conch package"
            ) from exc

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise CONCHUnavailableError(
                f"CONCH device {device!r} requested but CUDA is unavailable"
            )

        self.model_name = str(model_name)
        self.device = device
        self._torch = torch
        self.tokenizer = get_tokenizer()

        auth_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        kwargs: dict[str, Any] = {"device": device}
        if auth_token:
            kwargs["hf_auth_token"] = auth_token
        try:
            self.model, self._image_preprocess = create_model_from_pretrained(
                "conch_ViT-B-16",
                checkpoint_path=self.model_name,
                **kwargs,
            )
        except Exception as exc:
            raise CONCHUnavailableError(
                "Unable to load CONCH. Confirm that the official conch package is "
                "installed and that the active Hugging Face account has access to MahmoodLab/conch."
            ) from exc
        self.model.eval()

    def preprocess_image(self, image: Image.Image) -> Any:
        """Apply the official CONCH image transform."""
        return self._image_preprocess(image.convert("RGB"))

    def encode_preprocessed_images(
        self, tensors: list[Any]
    ) -> npt.NDArray[np.float32]:
        """Encode normalized projected image features for retrieval."""
        if not tensors:
            return np.empty((0, 0), dtype=np.float32)
        pixel_values = self._torch.stack(tensors).to(self.device)
        with self._torch.inference_mode():
            features = self.model.encode_image(
                pixel_values,
                proj_contrast=True,
                normalize=True,
            )
        return features.detach().float().cpu().numpy()

    def encode_text(self, text: str) -> npt.NDArray[np.float32]:
        """Encode one query using CONCH's native 128-token tokenizer."""
        tokens = _tokenize_conch_text(
            self.tokenizer, self._torch, text
        ).to(self.device)
        with self._torch.inference_mode():
            features = self.model.encode_text(tokens, normalize=True)
        return features[0].detach().float().cpu().numpy()


def default_retrieval_model(encoder_name: RetrievalEncoderName) -> str:
    """Return the default checkpoint for one retrieval encoder backend."""
    if encoder_name == "plip":
        return DEFAULT_PLIP_MODEL
    if encoder_name == "conch":
        return DEFAULT_CONCH_MODEL
    raise ValueError(f"Unsupported retrieval encoder: {encoder_name!r}")


def create_retrieval_encoder(
    encoder_name: RetrievalEncoderName,
    model_name: str | None = None,
    *,
    device: str = "cpu",
) -> RetrievalEncoder:
    """Create a retrieval encoder without importing optional backends eagerly."""
    resolved_model = model_name or default_retrieval_model(encoder_name)
    if encoder_name == "plip":
        return PLIPEncoder(resolved_model, device=device)
    if encoder_name == "conch":
        return CONCHEncoder(resolved_model, device=device)
    raise ValueError(f"Unsupported retrieval encoder: {encoder_name!r}")
