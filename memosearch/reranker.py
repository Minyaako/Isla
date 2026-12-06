"""Offline cross-encoder relevance ranking; raw logits are not probabilities."""
from functools import lru_cache
from pathlib import Path
import math

MODEL = Path(__file__).resolve().parents[1]/'models/bge-reranker-v2-m3'
REVISION = '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'

def ready():
    return (MODEL/'REVISION').exists() and (MODEL/'REVISION').read_text().strip() == REVISION and all(
        (MODEL/name).exists() for name in ('model.safetensors','config.json','tokenizer.json','tokenizer_config.json'))

@lru_cache(maxsize=1)
def model():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if not ready():
        raise RuntimeError('本地重排模型尚未就绪')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    encoder = AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float16 if device=='cuda' else torch.float32)
    encoder.to(device).eval()
    return tokenizer, encoder, device

@lru_cache(maxsize=24)
def score(query, passages):
    import torch
    tokenizer, encoder, device = model()
    scores = []
    with torch.inference_mode():
        for start in range(0,len(passages),8):
            pairs = [(query,text) for text in passages[start:start+8]]
            inputs = tokenizer(pairs,padding=True,truncation=True,max_length=1024,return_tensors='pt').to(device)
            scores.extend(encoder(**inputs).logits.view(-1).float().cpu().tolist())
    if not all(math.isfinite(v) for v in scores):
        raise RuntimeError('重排模型返回无效分数')
    return tuple(scores)
