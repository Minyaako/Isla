"""Download bytes matching the recorded official Qwen revision and LFS hashes."""
import json
from pathlib import Path
import download_reranker as download

if __name__=='__main__':
    download.INFO=json.loads(Path('data/qwen_embedding_provenance.json').read_text())
    download.DEST=Path('models/Qwen3-Embedding-0.6B')
    download.DEST.mkdir(parents=True,exist_ok=True)
    for item in download.INFO['files']:
        if item['name'] in {'config.json','tokenizer.json','tokenizer_config.json','model.safetensors'}:
            download.get_file(item)
    (download.DEST/'REVISION').write_text(download.INFO['revision'])
