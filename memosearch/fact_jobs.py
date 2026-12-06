"""Serialized, resumable-result local jobs, isolated from interactive retrieval."""
import json,subprocess,sys,threading
from pathlib import Path
from .fact_memory import ROOT,MODEL,cache_key,write_json

class FactJobs:
    def __init__(self):
        self.lock=threading.Lock();self.process=None;self.running_key=None

    def request(self,text,query,cap,start=False):
        query=str(query).strip()
        if not query or len(query)>300:raise ValueError('请输入1–300字的事实检索问题')
        key=cache_key(text,query,cap);folder=ROOT/'data/fact_memory'/key
        with self.lock:
            if (folder/'result.json').exists():
                result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
                # Return evidence, not raw model transcripts or duplicated context windows.
                result={k:v for k,v in result.items() if not k.startswith('raw_') and k!='passages'}
                return dict(state='complete',result=result)
            if self.process is not None and self.process.poll() is None:
                if self.running_key!=key: return dict(state='busy',stage='另一个事实任务正在运行，请稍后重试')
                path=folder/'status.json'
                return json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(state='running',stage='准备模型')
            if not start:
                path=folder/'status.json'
                data=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(state='idle')
                if data['state']=='running':return dict(state='failed',stage='任务已中断，可重新开始')
                return data
            if not (MODEL/'REVISION').exists():raise ValueError('本地事实模型尚未准备完成')
            from .qwen_embedding import index_path
            from .corpus import make_chunks
            if not index_path(make_chunks(text,overlap=80)).exists():raise ValueError('当前语料尚无Qwen语义索引')
            write_json(folder/'request.json',dict(text=text,query=query,cap=cap))
            write_json(folder/'status.json',dict(state='running',stage='准备本地模型',current=0,total=1))
            with (folder/'worker.log').open('w',encoding='utf-8') as log:
                self.process=subprocess.Popen([sys.executable,str(ROOT/'build_fact_memory.py'),str(folder/'request.json')],cwd=ROOT,
                    stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.running_key=key
            return dict(state='running',stage='准备本地模型',current=0,total=1)
