"""Verify potential incoming passages; no reference answer enters this module."""
def extract(question, text, generate):
    result=generate('只根据给定原文直接回答问题。若原文没有明确答案（包括只提及代词而没点明所问对象），返回空对象。否则返回JSON对象answer和quote；answer必须是明确的答案原词，quote必须是包含答案并直接支持问题的连续原文。不要使用书名、常识或其他段落补充。',{'问题':question,'原文':text},180)
    a=result.get('answer'); q=result.get('quote')
    if isinstance(a,str) and isinstance(q,str) and a.strip() and q in text and a in q and a not in ('这花','这花儿','他','她','它','不知道'):
        return dict(answer=a,quote=q)
    return None
