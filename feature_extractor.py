"""
feature_extractor.py
CLIP-based feature extraction module for the Image Retrieval System.

Responsible for: text embedding, image embedding, normalization, similarity utils.
Designed to be imported by teammate B for batch indexing and retrieval.

Usage:
    from feature_extractor import CLIPFeatureExtractor, cosine_similarity

Compatibility note:
    Tested against transformers >= 4.35 and transformers 5.x.
    We deliberately bypass CLIPModel.forward() and call sub-models directly
    (text_model / vision_model + their projection layers) because:
      - CLIPModel.forward() in 5.x requires BOTH pixel_values AND input_ids.
      - get_text_features() behavior changed across minor versions.
    The sub-model path is stable across all released versions.
"""

import os
import warnings
from typing import Optional

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# ---------------------------------------------------------------------------
# Module-level utility functions
# ---------------------------------------------------------------------------

def l2_normalize(features: np.ndarray) -> np.ndarray:
    """
    L2-normalize a feature vector or a batch of feature vectors.

    Args:
        features: shape (D,) for a single vector, or (N, D) for a batch.

    Returns:
        Normalized array with the same shape as input.
    """
    if features.ndim == 1:
        norm = np.linalg.norm(features)
        if norm < 1e-10:
            return features
        return features / norm

    # (N, D) case
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)  # avoid divide-by-zero
    return features / norms


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity between two 1-D vectors.

    Works correctly even if the inputs are not pre-normalized.

    Args:
        vec1: 1-D numpy array of shape (D,).
        vec2: 1-D numpy array of shape (D,).

    Returns:
        Cosine similarity as a Python float in [-1, 1].
    """
    v1 = vec1.ravel().astype(np.float64)
    v2 = vec2.ravel().astype(np.float64)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-10:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def cosine_similarity_matrix(
    query_features: np.ndarray,
    db_features: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise cosine similarity between query vectors and database vectors.

    Both inputs are L2-normalized internally, so pre-normalization is not required.

    Args:
        query_features: shape (D,) or (N, D) — query embeddings.
        db_features:    shape (M, D)          — database embeddings.

    Returns:
        Similarity matrix of shape (N, M).
        If query_features was 1-D, the output is still (1, M) for consistency.
    """
    q = query_features.astype(np.float32)
    d = db_features.astype(np.float32)

    if q.ndim == 1:
        q = q[np.newaxis, :]  # (1, D)

    q = l2_normalize(q)
    d = l2_normalize(d)

    # (N, D) @ (D, M) -> (N, M)
    return q @ d.T


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class CLIPFeatureExtractor:
    """
    Wraps the Hugging Face CLIP model for text and image feature extraction.

    Example (teammate B):
        extractor = CLIPFeatureExtractor()
        text_vec   = extractor.extract_text_feature("a dog on grass")
        image_vec  = extractor.extract_image_feature("dog.jpg")
        sim        = cosine_similarity(text_vec, image_vec)
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
        normalize: bool = True,
    ) -> None:
        """
        Initialize the CLIP model and processor.

        Args:
            model_name: HuggingFace model identifier.
            device:     "cuda" or "cpu". Auto-detected if None.
            normalize:  Whether to L2-normalize all output features by default.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.normalize = normalize

        print(f"[CLIPFeatureExtractor] Loading model '{model_name}' on {device} ...")
        try:
            self.processor: CLIPProcessor = CLIPProcessor.from_pretrained(model_name)
            self.model: CLIPModel = CLIPModel.from_pretrained(
                model_name,
                use_safetensors=False,
            )
        except Exception as exc:
            warnings.warn(
                "Online model loading failed. Retrying from the local Hugging Face cache. "
                f"Original error: {exc}"
            )
            self.processor = CLIPProcessor.from_pretrained(
                model_name,
                local_files_only=True,
            )
            self.model = CLIPModel.from_pretrained(
                model_name,
                local_files_only=True,
                use_safetensors=False,
            )
        self.model.eval()
        self.model.to(device)
        print(f"[CLIPFeatureExtractor] Ready. normalize={normalize}")

    # ------------------------------------------------------------------
    # Private encoding helpers — the only place we touch model internals
    # ------------------------------------------------------------------

    def _encode_text_inputs(self, text_inputs: dict) -> torch.Tensor:
        """
        Encode a batch of tokenized text inputs into projected embeddings.

        Calls text_model → pooler_output → text_projection, which mirrors
        what get_text_features() does internally but is immune to API changes
        in the top-level CLIPModel.forward().

        Args:
            text_inputs: dict with 'input_ids' and 'attention_mask' tensors,
                         already moved to self.device.

        Returns:
            Tensor of shape (batch, projection_dim).
        """
        text_outputs = self.model.text_model(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs.get("attention_mask"),
        )
        # pooler_output: representation of the [EOS] token, shape (batch, text_hidden_dim)
        pooled = text_outputs.pooler_output
        # project into the shared multimodal space
        return self.model.text_projection(pooled)  # (batch, projection_dim)

    def _encode_image_inputs(self, image_inputs: dict) -> torch.Tensor:
        """
        Encode a batch of processed image inputs into projected embeddings.

        Calls vision_model → pooler_output → visual_projection, mirroring
        get_image_features() but stable across API versions.

        Args:
            image_inputs: dict with 'pixel_values' tensor, already on self.device.

        Returns:
            Tensor of shape (batch, projection_dim).
        """
        vision_outputs = self.model.vision_model(
            pixel_values=image_inputs["pixel_values"],
        )
        # pooler_output: [CLS] token representation, shape (batch, vision_hidden_dim)
        pooled = vision_outputs.pooler_output
        return self.model.visual_projection(pooled)  # (batch, projection_dim)

    # ------------------------------------------------------------------
    # Text feature extraction
    # ------------------------------------------------------------------

    def extract_text_feature(self, text: str) -> np.ndarray:
        """
        Extract a single text embedding.

        Args:
            text: A non-empty string description.

        Returns:
            1-D numpy array of shape (D,).

        Raises:
            ValueError: If text is empty or whitespace-only.
        """
        if not text or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        # Only move text-related keys; processor may include unexpected keys.
        text_inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
            if k in ("input_ids", "attention_mask")
        }

        with torch.no_grad():
            features = self._encode_text_inputs(text_inputs)  # (1, D)

        vec = features[0].cpu().numpy().astype(np.float32)  # (D,)
        return l2_normalize(vec) if self.normalize else vec

    def extract_text_features_batch(
        self,
        texts: list[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Extract embeddings for a list of texts in mini-batches.

        Empty or whitespace-only strings in the list will cause a ValueError.
        Caller should clean the list before passing it in.

        Args:
            texts:      List of non-empty strings.
            batch_size: Number of texts processed per forward pass.

        Returns:
            2-D numpy array of shape (N, D).

        Raises:
            ValueError: If texts is empty, or if any element is blank.
        """
        if not texts:
            raise ValueError("texts list must not be empty.")

        # Validate up-front so B gets an early, readable error
        bad = [i for i, t in enumerate(texts) if not t or not t.strip()]
        if bad:
            raise ValueError(
                f"texts[{bad}] are empty or whitespace. "
                "Please remove blank entries before calling this method."
            )

        all_features: list[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            text_inputs = {
                k: v.to(self.device)
                for k, v in inputs.items()
                if k in ("input_ids", "attention_mask")
            }

            with torch.no_grad():
                features = self._encode_text_inputs(text_inputs)  # (B, D)

            batch_np = features.cpu().numpy().astype(np.float32)
            if self.normalize:
                batch_np = l2_normalize(batch_np)
            all_features.append(batch_np)

        return np.vstack(all_features)  # (N, D)

    # ------------------------------------------------------------------
    # Image feature extraction
    # ------------------------------------------------------------------

    def extract_image_feature(self, image_path: str) -> np.ndarray:
        """
        Extract a single image embedding from a file path.

        Args:
            image_path: Absolute or relative path to an image file.

        Returns:
            1-D numpy array of shape (D,).

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError:        If the file cannot be opened as an image.
        """
        if not os.path.isfile(image_path):
            raise FileNotFoundError(
                f"Image not found: '{image_path}'. "
                "Please check the path and try again."
            )

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            raise ValueError(
                f"Cannot open '{image_path}' as an image: {exc}"
            ) from exc

        return self._encode_pil_image(image)

    def extract_image_features_batch(
        self,
        image_paths: list[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Extract embeddings for a list of image file paths in mini-batches.

        Corrupted or missing images are skipped with a warning; the returned
        matrix contains only the features of successfully loaded images.
        Caller should cross-reference the returned count if needed.

        Args:
            image_paths: List of file paths.
            batch_size:  Number of images per forward pass.

        Returns:
            2-D numpy array of shape (N_valid, D).
            N_valid <= len(image_paths), depending on how many images load OK.

        Raises:
            ValueError: If image_paths is empty, or if ALL images fail to load.
        """
        if not image_paths:
            raise ValueError("image_paths list must not be empty.")

        # Load PIL images, skip bad ones
        valid_images: list[Image.Image] = []
        for path in image_paths:
            if not os.path.isfile(path):
                warnings.warn(f"[skip] File not found: '{path}'")
                continue
            try:
                img = Image.open(path).convert("RGB")
                valid_images.append(img)
            except Exception as exc:
                warnings.warn(f"[skip] Cannot open '{path}': {exc}")

        if not valid_images:
            raise ValueError(
                "All provided image paths failed to load. "
                "Please verify the paths and file integrity."
            )

        if len(valid_images) < len(image_paths):
            print(
                f"[CLIPFeatureExtractor] "
                f"{len(image_paths) - len(valid_images)} image(s) skipped, "
                f"{len(valid_images)} will be processed."
            )

        return self.extract_features_from_pil_images(valid_images, batch_size=batch_size)

    # ------------------------------------------------------------------
    # PIL-based batch extraction (useful when images are already in memory)
    # ------------------------------------------------------------------

    def extract_features_from_pil_images(
        self,
        images: list[Image.Image],
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Extract embeddings for a list of PIL Image objects.

        Useful when teammate B already has images loaded in memory (e.g., after
        downloading from a dataset), avoiding redundant disk I/O.

        Args:
            images:     List of PIL.Image objects (RGB recommended).
            batch_size: Number of images per forward pass.

        Returns:
            2-D numpy array of shape (N, D).

        Raises:
            ValueError: If images list is empty.
        """
        if not images:
            raise ValueError("images list must not be empty.")

        all_features: list[np.ndarray] = []

        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            image_inputs = {
                k: v.to(self.device)
                for k, v in inputs.items()
                if k in ("pixel_values",)
            }

            with torch.no_grad():
                features = self._encode_image_inputs(image_inputs)  # (B, D)

            batch_np = features.cpu().numpy().astype(np.float32)
            if self.normalize:
                batch_np = l2_normalize(batch_np)
            all_features.append(batch_np)

        return np.vstack(all_features)  # (N, D)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_feature_dim(self) -> int:
        """
        Return the dimensionality of CLIP's output embedding.

        Determined by the model's projection layer rather than a hard-coded
        constant, so it stays correct if a different CLIP variant is loaded.

        Returns:
            Integer, e.g. 512 for clip-vit-base-patch32.
        """
        return self.model.config.projection_dim

    def _encode_pil_image(self, image: Image.Image) -> np.ndarray:
        """Internal helper: encode a single PIL Image to a 1-D feature vector."""
        inputs = self.processor(images=[image], return_tensors="pt")
        image_inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
            if k in ("pixel_values",)
        }

        with torch.no_grad():
            features = self._encode_image_inputs(image_inputs)  # (1, D)

        vec = features[0].cpu().numpy().astype(np.float32)  # (D,)
        return l2_normalize(vec) if self.normalize else vec


# ---------------------------------------------------------------------------
# CLI / quick demo
# ---------------------------------------------------------------------------

def main() -> None:
    """Quick smoke-test. Run: python feature_extractor.py"""
    extractor = CLIPFeatureExtractor()

    # --- Text feature ---
    text = "a dog running on grass"
    text_vec = extractor.extract_text_feature(text)
    print(f"\nText : '{text}'")
    print(f"Shape: {text_vec.shape}  dtype={text_vec.dtype}")

    # --- Image feature ---
    test_image_path = "test.jpg"
    if os.path.isfile(test_image_path):
        image_vec = extractor.extract_image_feature(test_image_path)
        print(f"\nImage: '{test_image_path}'")
        print(f"Shape: {image_vec.shape}  dtype={image_vec.dtype}")

        sim = cosine_similarity(text_vec, image_vec)
        print(f"\nCosine similarity (text vs image): {sim:.4f}")
    else:
        print(
            f"\n[demo] '{test_image_path}' not found — skipping image demo.\n"
            "Place a JPEG named 'test.jpg' in the same folder and re-run."
        )

    # --- Feature dim ---
    print(f"\nFeature dimension: {extractor.get_feature_dim()}")


if __name__ == "__main__":
    main()
