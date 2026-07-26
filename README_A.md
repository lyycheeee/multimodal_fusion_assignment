# Module A — CLIP Feature Extractor

This module is part of the **Image Retrieval System** group project.  
It provides the core embedding layer: converting text or images into
fixed-length vectors using OpenAI's CLIP model (via Hugging Face Transformers).

**Authored by:** Student A (Algorithm Core)  
**Consumed by:** Student B (Vector Index & Search Engine)

---

## What this module does

| Function | Description |
|---|---|
| Text → vector | Encode a text query into a 512-D float32 vector |
| Image → vector | Encode an image file into a 512-D float32 vector |
| Batch encoding | Process hundreds / thousands of items efficiently |
| Similarity utils | `cosine_similarity` and `cosine_similarity_matrix` helpers |

All output vectors are **L2-normalized by default**, so they can be used
directly with cosine similarity search or fed straight into FAISS
(`IndexFlatIP` after normalization equals cosine search).

---

## Environment requirements

- **Python** ≥ 3.10
- **CUDA** optional but recommended for large-scale batch indexing

---

## Installation

```bash
pip install -r requirements.txt
```

If you have a GPU and want CUDA support, install the matching PyTorch version
from https://pytorch.org/get-started/locally/ **before** running the command
above. The module auto-detects GPU availability at runtime.

---

## Quick start

### Initialize

```python
from feature_extractor import CLIPFeatureExtractor, cosine_similarity

extractor = CLIPFeatureExtractor()
# Loads openai/clip-vit-base-patch32 on GPU if available, else CPU.
# First run downloads ~600 MB model weights from Hugging Face (cached afterwards).
```

You can also pass explicit options:

```python
extractor = CLIPFeatureExtractor(
    model_name="openai/clip-vit-base-patch32",
    device="cpu",       # force CPU
    normalize=True,     # L2-normalize outputs (default True)
)
```

---

### Extract a text vector

```python
vec = extractor.extract_text_feature("a dog running on grass")
print(vec.shape)   # (512,)
print(vec.dtype)   # float32
```

---

### Extract an image vector

```python
vec = extractor.extract_image_feature("path/to/image.jpg")
print(vec.shape)   # (512,)
```

---

### Batch text vectors

```python
texts = ["a cat", "a car", "a building on fire"]
features = extractor.extract_text_features_batch(texts, batch_size=16)
print(features.shape)   # (3, 512)
```

---

### Batch image vectors (typical usage for Student B)

```python
import os

image_dir = "dataset/images/"
image_paths = [
    os.path.join(image_dir, f)
    for f in os.listdir(image_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

# Corrupted/missing images are automatically skipped with a warning.
db_features = extractor.extract_image_features_batch(image_paths, batch_size=32)
print(db_features.shape)   # (N_valid, 512)
```

---

### Similarity computation

```python
from feature_extractor import cosine_similarity, cosine_similarity_matrix

# Single pair
sim = cosine_similarity(text_vec, image_vec)   # float in [-1, 1]

# One query vs. entire database  →  shape (1, N)
scores = cosine_similarity_matrix(query_vec, db_features)

# Multiple queries vs. database  →  shape (Q, N)
scores = cosine_similarity_matrix(query_features, db_features)
```

---

### Get feature dimension

```python
dim = extractor.get_feature_dim()   # 512 for clip-vit-base-patch32
```

---

## Output format summary

| Method | Input | Output shape | Normalized? |
|---|---|---|---|
| `extract_text_feature` | single string | `(512,)` | yes (default) |
| `extract_image_feature` | single path | `(512,)` | yes (default) |
| `extract_text_features_batch` | list of strings | `(N, 512)` | yes (default) |
| `extract_image_features_batch` | list of paths | `(N_valid, 512)` | yes (default) |
| `extract_features_from_pil_images` | list of PIL Images | `(N, 512)` | yes (default) |

`N_valid` may be less than the input count if some image files are corrupt or missing.

---

## Notes for Student B

- You can directly save `db_features` with `numpy.save("db_features.npy", db_features)`
  and load it later without re-running the extractor.
- Because vectors are pre-normalized, **FAISS `IndexFlatIP`** (inner product)
  is equivalent to cosine similarity — no extra normalization step needed before
  `index.add(db_features)`.
- If your dataset folder changes, just re-run the batch extraction and overwrite
  the saved `.npy` file.

---

## Run the built-in demo

```bash
python feature_extractor.py
```

Place a file named `test.jpg` in the same directory to see the full demo
(text feature + image feature + similarity score).
