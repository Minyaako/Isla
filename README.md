# Isla · 可塑性记忆

Isla 用原文回答需要跨回取证的问题。它把书中的经历存为短情景，用提问唤回情景及相邻上下文，再选出六段保留出处的原文。读者可以从一段原文连向遗漏的另一段，相似的提问随后有机会沿已记录的联系找回它。

[阅读论文（PDF）](site/paper.pdf) · [LaTeX 源码与可编辑流程图](paper/) · [冻结题与实验记录](evaluation/)

## 本地运行

需要 Python、PyTorch 和两个本地模型。项目附《红楼梦》《三国演义》的原文、情景索引和段落向量。两部小说的文本来源和校验值见 [红楼梦](data/hongloumeng.source.json) 与 [三国演义](data/sanguo.source.json)。

在仓库根目录运行以下命令。首次运行前会下载固定版本的 Qwen3-Embedding-0.6B 和 BGE-reranker-v2-m3，检索时使用本机算力。GPU 版 PyTorch 可按机器的 CUDA 环境安装。

```shell
python -m pip install -r requirements-reader.txt
python download_qwen_embedding.py
python download_reranker.py
python site_server.py --port 8765
```

打开 <http://127.0.0.1:8765/>，检索方式选择「情景联想 · Isla」。切到《红楼梦》，可试问「冷子兴当年在京城做哪一行生意，后来吃了官司托岳母去求情才知道他和贾府的哪个媳妇是亲戚？」。每段结果保留回目和原文位置。「连接另一段」可以按回目查找缺失证据，重新检索后可查看该段是否进入候选及前六。读者反馈保存在本机 SQLite 中，支持撤销。

首页「上传文章」可载入自己的 TXT、Markdown 或章节 JSON 文件。文章按正文分段，可用关键词查找并核对原文位置。上传页面使用会话语料和词项检索，刷新后可重新选择文件。

## 核对论文数据

```shell
python evaluation/revision6/verify.py
```

核查程序按小说原文的字符位置重算已存排名的事实命中情况，并输出逐题记录。两部小说共 120 道题，其中 98 道需要跨回取证。以六段为限，Isla 在其中找全 61 道，整问词项与向量融合后重排找全 53 道。读者反馈实验另有 10 道换线索题，逐题数据与首次检索分别计分。模型实时推理和已有排名核查是两个独立的入口。

## 编译论文

进入 `paper/`，用 XeLaTeX 连续编译两次 `Isla.tex`。网页使用的定稿位于 `site/paper.pdf`。
