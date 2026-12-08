(() => {
  const byId = id => document.getElementById(id);
  let article = null;

  async function post(route, payload) {
    const response = await fetch('/api/' + route, {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || '请求失败，请重试');
    return result;
  }

  function controls(busy) {
    byId('file').disabled = busy;
    byId('question').disabled = byId('submit').disabled = busy || !article;
  }

  byId('file').addEventListener('change', async event => {
    const file = event.target.files[0];
    if (!file) return;
    controls(true);
    byId('status').textContent = '正在载入文章…';
    try {
      article = await post('load',await readArticleFile(file));
      byId('loaded').textContent = article.name + ' · ' + article.characters.toLocaleString() + ' 字符';
      byId('evidence').replaceChildren();
      byId('question').value = '';
      byId('status').textContent = '文章已载入，可以提问。';
    } catch (error) { byId('status').textContent = error.message; }
    finally { byId('file').value = ''; controls(false); }
  });

  byId('ask').addEventListener('submit', async event => {
    event.preventDefault();
    const query = byId('question').value.trim();
    if (!query || !article) return;
    controls(true);
    byId('status').textContent = '正在检索原文…';
    const evidence = byId('evidence');
    evidence.replaceChildren();
    try {
      const data = await post('search',{query,corpus:article.corpus,mode:article.mode,
        cap:article.max_chapter,retrieval:'lexical'});
      const hits = data.direct.filter(hit => hit.score > 0);
      for (const {chunk} of hits) {
        const label = document.createElement('p');
        label.className = 'source';
        label.textContent = (article.chapters > 1 ? '第 ' + chunk.chapter + ' 章 · ' : '') +
          '正文位置 ' + chunk.start + '–' + chunk.end;
        const quote = document.createElement('blockquote');
        quote.textContent = chunk.text;
        evidence.append(label,quote);
      }
      byId('status').textContent = hits.length ? '找到 ' + hits.length + ' 段相关原文。' : '没有匹配原文，试试文中的人物或词语。';
    } catch (error) { byId('status').textContent = error.message; }
    finally { controls(false); }
  });
})();
