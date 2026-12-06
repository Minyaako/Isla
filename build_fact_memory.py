"""One isolated local fact job. Exit releases instruction-model GPU memory."""
import argparse,json,os
from pathlib import Path
from contextlib import nullcontext
from sidehub import Run
from memosearch.fact_memory import build,write_json

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('request');args=parser.parse_args()
    path=Path(args.request);request=json.loads(path.read_text(encoding='utf-8'))
    status=path.with_name('status.json');result=path.with_name('result.json')
    configured=bool(os.environ.get('SIDEHUB_CONFIG') or os.environ.get('SIDEHUB_URL') or (Path.home()/'.side-screen-hub/experiments/experiment-connection.json').exists())
    try:
        with Run('MemoSearch 完整事实与跨回目拼接',project='MemoSearch',source='local-memosearch',kind='local') if configured else nullcontext(None) as run:
            def progress(current,total,stage):
                write_json(status,dict(state='running',current=current,total=total,stage=stage))
                print(stage,current,total,flush=True)
                if run:run.update(current,total,unit='batches',stage=stage)
            data=build(request['text'],request['query'],request['cap'],progress)
            write_json(result,data);write_json(status,dict(state='complete',stage='完成'))
    except Exception as error:
        write_json(status,dict(state='failed',stage='处理失败',error=type(error).__name__))
        raise
