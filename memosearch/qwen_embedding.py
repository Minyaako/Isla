"""Offline Qwen3 embedding; independent cache and official last-token pooling."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/Qwen3-Embedding-0.6B'
REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
INSTRUCTION = 'Instruct: Given a question about a Chinese novel, retrieve passages that answer the question, matching the event and the roles of its participants.\nQuery:'

def index_path(chunks):
    payload = [REVISION, 'last-normalized-left-1024-v1', [(c.id,c.chapter_title,c.text) for c in chunks]]
    key = sha256(json.dumps(payload,ensure_ascii=False).encode()).hexdigest()
    return ROOT/'data/embeddings'/('qwen-'+key+'.npy')

@lru_cache(maxsize=1)
def model():
    import torch
    from transformers import AutoModel, AutoTokenizer
    if (MODEL/'REVISION').read_text().strip() != REVISION:
        raise ValueError('Qwen model revision mismatch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,padding_side='left')
    encoder = AutoModel.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,use_safetensors=True,
                                       torch_dtype=torch.float16 if device=='cuda' else torch.float32,
                                       attn_implementation='sdpa').to(device).eval()
    return tokenizer,encoder,device

def encode(texts, progress=None, batch_size=8):
    import torch
    tokenizer,encoder,device = model()
    results=[]
    with torch.inference_mode():
        for start in range(0,len(texts),batch_size):
            inputs=tokenizer(texts[start:start+batch_size],padding=True,truncation=True,max_length=1024,return_tensors='pt').to(device)
            # Left padding ensures every row's last token is real, independent of batch length.
            vectors=torch.nn.functional.normalize(encoder(**inputs).last_hidden_state[:,-1].float(),p=2,dim=1)
            results.append(vectors.cpu().numpy())
            if progress: progress(min(start+batch_size,len(texts)),len(texts))
    return np.concatenate(results).astype(np.float32)

@lru_cache(maxsize=64)
def query_vector(text):
    return encode([INSTRUCTION+text])[0]

class LocalEncoder:
    def encode(self,texts,**kwargs):
        return np.stack([query_vector(t) for t in texts])

def attach(engine):
    path=index_path(engine.chunks)
    if not path.exists() or not (MODEL/'REVISION').exists(): return False
    if (MODEL/'REVISION').read_text().strip()!=REVISION: return False
    vectors=np.load(path,allow_pickle=False)
    if vectors.shape!=(len(engine.chunks),1024) or not np.isfinite(vectors).all():
        raise ValueError('Qwen 语义索引无效，请重建')
    engine.embedding_vectors=vectors
    engine.embedding_model=LocalEncoder()
    engine.embedding_model_id='Qwen/Qwen3-Embedding-0.6B@'+REVISION
    return True
