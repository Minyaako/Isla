"""Offline BGE CLS embeddings, keyed by model revision and exact passages."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models' / 'bge-small-zh-v1.5'
REVISION = '7999e1d3359715c523056ef9478215996d62a620'
INSTRUCTION = '为这个句子生成表示以用于检索相关文章：'


def index_path(chunks):
    payload = [REVISION, 'cls-normalized-v1', [(c.id, c.chapter_title, c.text) for c in chunks]]
    key = sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    return ROOT / 'data' / 'embeddings' / (key + '.npy')


@lru_cache(maxsize=1)
def model():
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder.to(device).eval()
    return tokenizer, encoder, device


def encode(texts, progress=None, batch_size=32):
    import torch
    tokenizer, encoder, device = model()
    results = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start+batch_size], padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
            vectors = torch.nn.functional.normalize(encoder(**inputs).last_hidden_state[:, 0], p=2, dim=1)
            results.append(vectors.cpu().numpy())
            if progress:
                progress(min(start+batch_size, len(texts)), len(texts))
    return np.concatenate(results).astype(np.float32)


class LocalEncoder:
    def encode(self, texts, **kwargs):
        return np.stack([query_vector(text) for text in texts])


@lru_cache(maxsize=64)
def query_vector(text):
    return encode([INSTRUCTION + text])[0]


def attach(engine):
    path = index_path(engine.chunks)
    if not path.exists() or not (MODEL / 'model.safetensors').exists():
        return False
    vectors = np.load(path, allow_pickle=False)
    if vectors.shape != (len(engine.chunks), 512) or not np.isfinite(vectors).all():
        raise ValueError('语义索引形状或数值无效，请重新构建')
    engine.embedding_vectors = vectors
    engine.embedding_model = LocalEncoder()
    engine.embedding_model_id = 'BAAI/bge-small-zh-v1.5@' + REVISION
    return True
