/* MemoSearch integrated UI. Retrieval and model extraction run in the local Python API. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const human = n => Number(n || 0).toLocaleString('zh-CN');
  const state = {corpus:null, mode:'auto', revision:0, search:0, evidence:0, reader:0, loading:false, poll:null};
  const context = () => ({corpus:state.corpus?.corpus, mode:state.mode, retrieval:$('retrievalMode').value, cap:Number($('chapterLimit').value)});
  let factRequest=0,factTimer=null,factData=null;
  function clearFacts() {
    ++factRequest;clearTimeout(factTimer);factData=null;document.dispatchEvent(new CustomEvent('memory:clear'));
    $('factResults').replaceChildren();$('exportFacts').disabled=true;$('buildFacts').disabled=false;
    $('factStatus').textContent='范围已更新。可提取并拼接当前阅读范围内的事实；已有结果会从缓存读取。';
  }
  function renderFacts(data) {
    factData=data;document.dispatchEvent(new CustomEvent('memory:facts',{detail:data}));const selected=new Set(data.selected),byid=new Map(data.facts.map(f=>[f.id,f]));
    if(data.intent==='multi_episode_evidence') {
      $('factResults').innerHTML=`<p>${esc(data.scope)}。${esc(data.verification)}。</p><p>问题线索：${esc(data.cues.join(' / '))}</p><div class="memory-layout"><div><h3>跨回目原文证据 · ${data.facts.length}</h3>${data.facts.map(f=>`<article class="memory-card"><span class="tag">第 ${f.chapter} 回 · 原文上下文</span><h3>${esc(f.summary)}</h3><blockquote>${esc(f.quote)}</blockquote><small>证据 [${f.start}, ${f.end}) · 相关度 ${f.score.toFixed(3)}（非正确概率）</small><div><button type="button" class="btn btn-outline" data-fact-open="${esc(f.id)}">查看完整原文</button></div></article>`).join('')}</div><aside class="fact-chain"><h3>跨回目线索对照 · ${data.links.length}</h3>${data.links.map(l=>`<article class="memory-card"><strong>第 ${byid.get(l.source).chapter} 回 ↔ 第 ${byid.get(l.target).chapter} 回</strong><p>${esc(l.reason)}</p><blockquote>${esc(l.source_quote)}</blockquote><blockquote>${esc(l.target_quote)}</blockquote></article>`).join('')||'<p>暂无满足条件的跨回目线索。</p>'}</aside></div><details><summary>模型解释审计（${data.audit.length}条；隔离内容不作为事实使用）</summary>${data.audit.map(a=>`<article class="memory-card"><strong>${esc(a.id)} · 第 ${a.chapter} 回 · ${esc(a.status)}</strong><p>模型曾输出：${esc(a.summary)}</p><p>${esc(a.reasons.join('；'))}</p><blockquote>${esc(a.quote)}</blockquote></article>`).join('')||'<p>本次直接构建原文证据节点，未运行事实摘要抽取。</p>'}</details>`;
      $('exportFacts').disabled=false;return;
    }
    const card=f=>`<article class="memory-card"><span class="tag">第 ${f.chapter} 回 · ${esc(f.state)}</span><h3>${esc(f.summary)}</h3><p class="people-line">${esc(f.actor||'施事未明')} → ${esc(f.action)} → ${esc(f.patient||'受事未明')}</p><blockquote>${esc(f.quote)}</blockquote><small>证据定位 [${f.start}, ${f.end}) · ${esc(f.id)}</small><div><button type="button" class="btn btn-outline" data-fact-open="${esc(f.id)}">查看完整原文</button></div></article>`;
    const main=data.facts.filter(f=>selected.has(f.id)),other=data.facts.filter(f=>!selected.has(f.id));
    if(data.intent==='statement_origin') {
      $('factResults').innerHTML=`<p>${esc(data.scope)}。${esc(data.verification)}。</p><div class="memory-layout"><div><h3>说法来源与转述证据 · ${main.length}</h3>${main.map(f=>`<article class="memory-card"><span class="tag">第 ${f.chapter} 回 · ${esc(f.state)}</span><h3>${esc(f.claim||f.summary)}</h3><p>转述者：${esc(f.speaker||'未明确')}<br>说法归于：${esc(f.attributed_source||'未明确')}<br>接收者：${esc(f.recipient||'未明确')}</p><blockquote>${esc(f.quote)}</blockquote><small>角色保留原文称谓 · 证据 [${f.start}, ${f.end})</small><div><button type="button" class="btn btn-outline" data-fact-open="${esc(f.id)}">查看完整原文</button></div></article>`).join('')||'<p>当前范围未找到来源证据。</p>'}</div><aside class="fact-chain"><h3>跨回目转述对照 · ${data.links.length}</h3>${data.links.map(l=>`<article class="memory-card"><strong>第 ${byid.get(l.source).chapter} 回 ↔ 第 ${byid.get(l.target).chapter} 回</strong><p>${esc(l.reason)}</p><blockquote>${esc(l.source_quote)}</blockquote><blockquote>${esc(l.target_quote)}</blockquote></article>`).join('')||'<p>尚无满足文本对照条件的连接。各回目证据可独立核对。</p>'}</aside></div>`;
      $('exportFacts').disabled=false;return;
    }
    const memory=data.memory;
    const mechanism=memory?`<article class="memory-card"><h3>事件锚点与工作记忆</h3><p>${memory.anchor?`第 ${memory.anchor.chapter} 回 · 核心对象 ${esc(memory.anchor.focus)} · ${esc(memory.anchor.id)}`:esc(memory.reason)}</p><p>已覆盖线索：${esc((memory.slots_covered||[]).join(' / ')||'暂无')} · 定向补充 ${data.completion?.rounds||0} 轮</p><details><summary>查看候选竞争与排除理由</summary>${(memory.trace||[]).map(t=>`<p><strong>${esc(t.id)} · 第 ${t.chapter} 回 · ${t.accepted?'保留':'未纳入'}</strong><br>${esc(byid.get(t.id)?.summary||'')}<br>激活 ${t.activation.toFixed(3)} · 竞争差 ${t.competition_margin.toFixed(3)} · ${esc(t.reasons.join('；')||'约束通过')}</p>`).join('')}<p>分数为检索信号，不是事实正确概率。</p></details></article>`:'';
    $('factResults').innerHTML=`<p>${esc(data.scope)}。${esc(data.verification)}。</p>${mechanism}<div class="memory-layout"><div><h3>事件事实候选 · ${main.length}</h3>${main.map(card).join('')||'<p>尚未找到足够证据支持的核心事实。</p>'}</div><aside class="fact-chain"><h3>待核验关系 · ${data.links.length}</h3>${data.links.map(l=>`<article class="memory-card"><strong>第 ${byid.get(l.source).chapter} 回 → 第 ${byid.get(l.target).chapter} 回 · ${esc(l.relation)}</strong><p>${esc(l.reason)}</p><p>来源事实：${esc(byid.get(l.source).summary)}</p><blockquote>${esc(l.source_quote)}</blockquote><p>关联事实：${esc(byid.get(l.target).summary)}</p><blockquote>${esc(l.target_quote)}</blockquote><button type="button" class="btn btn-outline" data-fact-open="${esc(l.target)}">核对关联原文</button></article>`).join('')||'<p>未找到有足够证据的跨回目连接；不以共同人物自动连线。</p>'}</aside></div><details><summary>其他抽取事实与待核验材料（${other.length}）</summary>${other.map(card).join('')}</details>`;
    $('exportFacts').disabled=false;
  }
  async function factJob(start=false,request=++factRequest,revision=state.revision,body={...context(),query:$('factQuery').value.trim()}) {
    if(!state.corpus)return;
    $('buildFacts').disabled=true;
    try {
      const data=await api(start?'facts':'facts-status',body);
      if(request!==factRequest||revision!==state.revision)return;
      if(data.state==='complete') {renderFacts(data.result);$('factStatus').textContent=`生成完成：${data.result.facts.length} 条${data.result.intent==='multi_episode_evidence'?'原文证据':'事实候选'}，${data.result.links.length} 条待核验关系。可逐段打开原文。`;$('buildFacts').disabled=false;return;}
      $('factStatus').textContent=(data.stage||'尚未生成')+(data.total?` · ${data.current}/${data.total}`:'');
      if(data.state==='running')factTimer=setTimeout(()=>factJob(false,request,revision,body),2000);
      else $('buildFacts').disabled=false;
    } catch(error) {if(request===factRequest&&revision===state.revision){$('factStatus').textContent=error.message;$('buildFacts').disabled=false;}}
  }
  $('factForm').addEventListener('submit',e=>{e.preventDefault();clearTimeout(factTimer);$('factResults').replaceChildren();$('exportFacts').disabled=true;factData=null;factJob(true);});
  $('exportFacts').addEventListener('click',()=>{if(!factData)return;const url=URL.createObjectURL(new Blob([JSON.stringify(factData,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='cross-chapter-facts.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  $('factResults').addEventListener('click',e=>{const button=e.target.closest('[data-fact-open]');if(button&&factData){const f=factData.facts.find(f=>f.id===button.dataset.factOpen);if(f)openReader(f.chunk,f);}});
  let memoryRequest=0, memoryOffset=0, memoryTotal=0;
  function clearMemory() {
    ++memoryRequest; memoryOffset=0; memoryTotal=0;
    $('memoryList').replaceChildren(); $('memoryRelated').replaceChildren();
    $('memoryPerson').innerHTML='<option value="">全部人物</option>';
    $('memoryChapter').innerHTML='<option value="0">全部回目</option>';
    $('memoryStatus').textContent='正在读取当前范围的情景记忆…';
    $('memoryPrev').disabled=true; $('memoryNext').disabled=true; $('exportMemory').disabled=true;
  }
  function memoryCard(e, related=false) {
    const roles=e.participants.map(p=>`${p.entity}（${p.role}）`).join(' / ');
    const facts=[['时间线索',e.time_expressions],['地点线索',e.locations],['否定线索',e.negation]];
    return `<article class="memory-card"><span class="tag">第 ${e.chapter} 回 · 模型事件候选</span><h3>${esc(e.title)}</h3><p class="people-line">${esc(roles)}</p><p>${esc(e.text)}</p><details><summary>情景字段与证据位置</summary><ul>${e.arguments.map(a=>`<li>${esc(a.role)}：${esc(a.text)}</li>`).join('')}</ul>${facts.map(([label,items])=>`<p>${label}：${esc(items.map(a=>a.text).join(' / ')||'未提取')}</p>`).join('')}<small>章内范围 [${e.start}, ${e.end}) · ${esc(e.source)} · 角色沿用模型标注，未赋予置信概率</small></details><div class="memory-actions">${e.chunks.length?`<button class="btn btn-outline" type="button" data-open="${esc(e.chunks[0])}">查看原文</button>`:''}${!related?`<button class="btn btn-outline" type="button" data-memory="${esc(e.id)}">跨回目关联</button>`:''}</div></article>`;
  }
  async function loadMemory(reset=false) {
    if(!state.corpus || state.loading) return;
    const revision=state.revision, request=++memoryRequest;
    if(reset) memoryOffset=0;
    $('memoryStatus').textContent='读取情景记忆…'; $('memoryRelated').replaceChildren();
    $('memoryList').replaceChildren(); $('memoryPrev').disabled=true; $('memoryNext').disabled=true;
    try {
      const data=await api('memory',{...context(),person:$('memoryPerson').value,predicate:$('memoryPredicate').value.trim(),chapter:Number($('memoryChapter').value),offset:memoryOffset});
      if(revision!==state.revision || request!==memoryRequest) return;
      if(!data.automatic) { $('memoryStatus').textContent='情景记忆需要本地自动抽取结果；当前为人工基线。'; return; }
      const person=$('memoryPerson').value, chapter=$('memoryChapter').value;
      $('memoryPerson').innerHTML='<option value="">全部人物</option>'+data.people.map(p=>`<option value="${esc(p)}">${esc(p)}</option>`).join(''); $('memoryPerson').value=person;
      $('memoryChapter').innerHTML='<option value="0">全部回目</option>'+data.chapters.map(c=>`<option value="${c}">第 ${c} 回</option>`).join(''); $('memoryChapter').value=chapter;
      memoryTotal=data.total;
      $('memoryStatus').textContent=`当前范围：${human(data.stats.episodes)} 个情景，覆盖 ${data.stats.chapters} 回，${human(data.stats.cross_chapter_people)} 位人物跨回目出现。筛选 ${human(data.total)} 条，显示 ${data.total?memoryOffset+1:0}–${Math.min(memoryOffset+12,data.total)}。`;
      $('memoryList').innerHTML=data.episodes.map(e=>memoryCard(e)).join('')||'<p class="no-results">当前筛选没有情景，请更换人物、行为词或回目。</p>';
      $('memoryRelated').innerHTML='<p class="no-results">点击事件的“跨回目关联”，查看关联依据。</p>';
      $('memoryPrev').disabled=memoryOffset===0; $('memoryNext').disabled=memoryOffset+12>=data.total; $('exportMemory').disabled=false;
    } catch(error) { if(revision===state.revision && request===memoryRequest) $('memoryStatus').textContent=error.message; }
  }
  async function relatedMemory(event) {
    const revision=state.revision,request=++memoryRequest;
    $('memoryRelated').textContent='读取跨回目关联…';
    try {
      const data=await api('memory',{...context(),event});
      if(revision!==state.revision || request!==memoryRequest) return;
      $('memoryRelated').innerHTML=`<h3>第 ${data.episode.chapter} 回 · ${esc(data.episode.title)}</h3><p>关联到 ${data.related_chapters} 个其他回目，下方每回选取一条代表情景，最多展示 6 回。</p>`+data.links.map(l=>`<div class="memory-link"><p><strong>${esc(l.order)} · 第 ${l.episode.chapter} 回</strong><br/>共同参与者：${esc(l.shared_people.join(' / '))}${l.same_role_people.length?'<br/>相同论元角色：'+esc(l.same_role_people.join(' / ')):''}${l.same_predicate?'<br/>相同谓词：'+esc(l.episode.predicate.text):''}</p>${memoryCard(l.episode,true)}</div>`).join('')+(data.links.length?'':'<p>当前阅读范围内没有共享参与者的其他回目情景。</p>');
    } catch(error) { if(revision===state.revision && request===memoryRequest) $('memoryRelated').textContent=error.message; }
  }
  $('memoryForm').addEventListener('submit',e=>{e.preventDefault();loadMemory(true);});
  for(const id of ['memoryPerson','memoryPredicate']) $(id).addEventListener('change',()=>{$('memoryChapter').value='0';loadMemory(true);});
  $('memoryChapter').addEventListener('change',()=>loadMemory(true));
  $('memoryPrev').addEventListener('click',()=>{memoryOffset=Math.max(0,memoryOffset-12);loadMemory();});
  $('memoryNext').addEventListener('click',()=>{if(memoryOffset+12<memoryTotal) {memoryOffset+=12;loadMemory();}});
  $('memoryList').addEventListener('click',e=>{const button=e.target.closest('[data-memory]');if(button) relatedMemory(button.dataset.memory);});
  $('exportMemory').addEventListener('click',async()=>{
    const revision=state.revision;
    try {const data=await api('memory-export',context());if(revision!==state.revision)return;
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      const a=document.createElement('a');a.href=url;a.download='episodic-memory.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    } catch(error) {notice(error.message,'error');}
  });
  function status(text, kind='ok') { $('statusText').textContent=text; $('statusDot').className='dot'+(kind==='busy'?' busy':kind==='error'?' bad':''); }
  function notice(text, kind='info') { $('notice').textContent=text; $('notice').className='notice show '+kind; }
  async function api(route, data) {
    const controller = new AbortController(), timer=setTimeout(() => controller.abort(), 90000);
    try {
      const response=await fetch('/api/'+route, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data), signal:controller.signal});
      const result=await response.json();
      if(!response.ok) throw Error(result.error || '本地服务请求失败');
      return result;
    } finally { clearTimeout(timer); }
  }
  function busy(value) {
    state.loading=value;
    for(const id of ['loadFull','loadSample','importBtn','graphMode','retrievalMode','chapterLimit','buildAuto']) $(id).disabled=value;
    $('searchForm').querySelector('button').disabled=value;
  }
  function clearResults() {
    clearFacts();
    document.dispatchEvent(new CustomEvent('memory:reset'));
    clearMemory();
    for(const id of ['directResults','assocResults']) $(id).innerHTML='<div class="no-results">等待检索结果</div>';
    $('networkSvg').replaceChildren(); $('networkInfo').textContent='—';
    $('directCount').textContent='0 RESULTS'; $('assocCount').textContent='0 RESULTS';
    $('mentionTable').replaceChildren(); $('eventEvidence').replaceChildren();
    $('personSelect').replaceChildren(); $('evidenceStatus').textContent='';
  }
  function updateCorpus(info) {
    clearFacts();
    state.corpus=info; state.mode=info.mode;
    $('graphMode').value=info.mode;
    $('graphMode').querySelector('[value="auto"]').disabled=!info.automatic_ready;
    $('buildAuto').hidden=info.automatic_ready;
    $('corpusBadge').className='corpus-badge'+(info.kind==='sample'?'':' real');
    $('corpusBadge').textContent=info.kind==='full'?'本地全文已加载':info.kind==='sample'?'人工剧情样例':'自定义语料';
    $('corpusNote').textContent=info.name+' · '+human(info.characters)+' 字符';
    document.querySelector('.corpus-card>strong').textContent=info.name;
    document.querySelector('.corpus-card>span').textContent=info.kind==='full'?'中文古典长篇小说 · 演示语料':info.kind==='sample'?'人工剧情样例':'用户导入语料';
    $('chapterLimit').max=info.max_chapter; $('chapterLimit').value=info.max_chapter;
    $('chapterLimitText').textContent='第 '+info.max_chapter+' 回';
    $('sourceLabel').textContent=info.kind==='full'?'本地全文：hankinghu/literature-books 公开 TXT':info.kind==='sample'?'人工编写的剧情概述，非小说原文':'用户导入：'+info.name;
    $('buildProgress').textContent=info.automatic_ready?'本地抽取缓存已就绪':'新语料可点击构建自动图；完成前使用人工基线。';
  }
  async function loadCorpus(payload) {
    const revision=++state.revision; ++state.search; ++state.evidence; ++state.reader;
    clearFacts();
    busy(true); status('载入语料…','busy');
    try {
      const info=await api('load',payload);
      if(revision!==state.revision) return;
      clearTimeout(state.poll); updateCorpus(info); clearResults();
      notice(info.kind==='sample'?'当前是人工改写的小样例，不能用于评价全文检索效果。':'已载入 '+info.name+'。检索与模型处理均在本机运行。','success');
    } catch(error) { notice('载入失败：'+error.message+'。此前已载入语料保持不变。','error'); status('载入失败','error'); }
    finally { if(revision===state.revision) busy(false); }
    if(state.corpus && revision===state.revision) await runSearch();
  }
  function markText(text, query) {
    const terms=[...new Set((query.match(/[\u3400-\u9fff]{2,4}|[a-zA-Z0-9]{2,}/g)||[]))];
    if(!terms.length) return esc(text);
    const pattern=new RegExp(terms.map(t=>t.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|'),'g');
    let last=0, output='';
    for(const match of text.matchAll(pattern)) { output+=esc(text.slice(last,match.index))+'<mark>'+esc(match[0])+'</mark>'; last=match.index+match[0].length; }
    return output+esc(text.slice(last));
  }
  function renderHits(id, hits, query, associated) {
    if(!hits.length) { $(id).innerHTML='<div class="no-results">当前阅读范围内没有结果。请尝试明确的人名或原文关键词。</div>'; return; }
    $(id).innerHTML=hits.map((h,i)=>{
      const c=h.chunk, evidence=h.answer_evidence, text=evidence?evidence.quote:c.text.slice(0,220)+(c.text.length>220?'…':'');
      const evidenceLabel=evidence?`<p class="answer-evidence-label">关系证据候选 · ${evidence.status==='reported'?'转述／指控，内容需核对':'原文叙述，关系需核对'}</p>`:'';
      const reason=evidence?'事件关系与原文复核':associated?(h.direct_rank?'直接召回 + 图激活':'关联补充'):'直接匹配';
      const focus=h.highlights?.length?'<details><summary>查看聚焦原句（候选）</summary>'+h.highlights.map(x=>'<p>'+esc(x.quote)+'</p>').join('')+'</details>':'';
      const path=h.association_path?.length>1?'<details><summary>查看联想路径</summary><p>'+esc(h.association_path.join(' → '))+'</p></details>':'';
      return `<article class="result"><div class="result-title"><button type="button" data-open="${esc(c.id)}">第 ${c.chapter} 回 · ${esc(c.chapter_title)}</button><span class="result-score">#${i+1}</span></div>${evidenceLabel}<p class="result-body">${markText(text,query)}</p><div class="result-meta"><span>片段 ${esc(c.id)}</span><span class="tag ${associated?'assoc':''}">${esc(reason)}</span></div><p class="people-line">${esc((c.entities||[]).slice(0,6).join(' / '))}</p>${path}${focus}</article>`;
    }).join('');
  }
  function renderNetwork(network) {
    const groups={entity:[],event:[],chunk:[]};
    for(const n of network.nodes) groups[n.type]?.push(n);
    const positions=new Map();
    for(const [type,nodes] of Object.entries(groups)) nodes.forEach((n,i)=>positions.set(n.id,{...n,x:{entity:100,event:320,chunk:540}[type],y:32+i*(240/Math.max(1,nodes.length-1))}));
    const colors={entity:'#667d98',event:'#bd8063',chunk:'#d65b37'};
    $('networkSvg').innerHTML=network.edges.map(edge=>{
      const a=positions.get(edge.source),b=positions.get(edge.target);
      return a&&b?`<path class="net-edge" data-source="${esc(edge.source)}" data-target="${esc(edge.target)}" d="M ${a.x} ${a.y} C ${(a.x+b.x)/2} ${a.y}, ${(a.x+b.x)/2} ${b.y}, ${b.x} ${b.y}"><title>${esc(edge.relation)}</title></path>`:'';
    }).join('')+[...positions.values()].map(n=>`<g class="net-node" data-node="${esc(n.id)}" data-type="${esc(n.type)}" ${n.chunk?`data-open="${esc(n.chunk)}" role="button" tabindex="0" aria-label="打开${esc(n.label)}原文"`:''}><title>${esc(n.label)}</title><circle cx="${n.x}" cy="${n.y}" r="13" fill="${colors[n.type]}"/><text class="net-text" text-anchor="middle" x="${n.x}" y="${n.y+29}">${esc(n.type==='chunk'?n.label.split(' · ')[0]:n.label.slice(0,12))}</text></g>`).join('');
    $('networkInfo').textContent=network.nodes.length+' 个节点 · '+network.edges.length+' 条真实关系';
  }
  async function runSearch() {
    if(!state.corpus || state.loading) return;
    const query=$('query').value.trim();
    if(!query) { ++state.search; ++state.evidence; clearResults(); notice('请输入检索问题。','error'); return; }
    const revision=state.revision, request=++state.search; ++state.evidence;
    clearFacts(); $('factQuery').value=query;
    clearResults(); loadMemory(true); $('exportEvents').disabled=true; status(/为什么|为何|何故|缘何|什么原因|起因|前因|谁|何时|什么时候|多少|后来|真的/.test(query)&&$('retrievalMode').value!=='lexical'?'正在定位事件、补充关系证据并核对原文，首次可能需要一两分钟…':'正在检索…','busy');
    try {
      const result=await api('search',{...context(),query});
      if(revision!==state.revision || request!==state.search) return;
      renderHits('directResults',result.direct,query,false); renderHits('assocResults',result.associated,query,true);
      $('directCount').textContent=result.direct.length+' RESULTS'; $('assocCount').textContent=result.associated.length+' RESULTS';
      $('directMethod').textContent=result.retrieval==='rerank'?'候选召回 + BGE 深度重排':result.retrieval==='hybrid'?'BM25 + BGE 本地语义召回':'BM25 · 关键词检索';
      $('semanticStatus').textContent=result.retrieval==='rerank'?(result.semantic_ready?'本地语义召回与重排已启用':'关键词候选 + 本地重排；当前语料无向量索引'):result.semantic_ready?(result.retrieval==='hybrid'?'本地 BGE 语义索引已启用':'关键词对照模式；语义索引可用'):'当前语料没有语义索引，使用关键词检索';
      if($('retrievalMode').value==='rerank' && !result.reranker_ready) $('semanticStatus').textContent='重排模型未就绪；'+$('semanticStatus').textContent;
      if(result.retrieval==='qwen' || result.retrieval==='qwen_hybrid') {
        $('directMethod').textContent=result.retrieval==='qwen'?'Qwen3 · 纯向量语义检索':'BM25 + Qwen3 语义召回';
        $('semanticStatus').textContent='本地 Qwen3-Embedding-0.6B 已启用';
      }
      $('timing').textContent=`直接 ${result.timing.direct} ms · 联想 ${result.timing.associated} ms`;
      for(const [id,key] of [['metricChapters','chapters'],['metricChunks','chunks'],['metricPeople','people'],['metricEvents','events']]) $(id).textContent=human(result.metrics[key]);
      $('eventKind').textContent=state.mode==='auto'?'AUTO':'CURATED'; renderNetwork(result.network); document.dispatchEvent(new CustomEvent('memory:result',{detail:{...result,query}}));
      $('personSelect').innerHTML=result.people.map(p=>`<option value="${esc(p)}">${esc(p)}</option>`).join('');
      $('personSelect').disabled=!result.people.length; $('exportEvents').disabled=state.mode!=='auto';
      $('evidenceStatus').textContent=state.mode==='manual'?'当前是人工种子基线；切换自动模式后可查看模型证据。':'';
      status(result.question_plan && result.question_plan.intent!=='relevance'?(result.question_plan.evidence_count?`已找到 ${result.question_plan.evidence_count} 条关系证据候选，请核对原文`:'未选出足够的回答证据，当前保留相关片段'):state.mode==='auto'?'本地自动图已就绪':'人工基线已就绪');
      if(result.retrieval==='memory') { directMethod.textContent='BM25 + Qwen3 基线'; semanticStatus.textContent='分问题召回 → 有界线索传播 → 原句聚焦；连线表示检索线索'; status('联想实验完成，可展开路径与聚焦原句'); }
      if(result.retrieval==='detail') {
        $('directMethod').textContent='原文细节检索';
        $('semanticStatus').textContent='问题与候选原文逐段匹配，保留语义召回结果';
      }
      if(result.people.length) await loadEvidence();
    } catch(error) { if(revision===state.revision && request===state.search) {status('检索失败','error'); notice(error.message,'error');} }
  }
  async function loadEvidence() {
    const person=$('personSelect').value;
    if(!person || state.mode!=='auto') return;
    const revision=state.revision, request=++state.evidence;
    $('evidenceStatus').textContent='读取人物与事件证据…';
    $('mentionTable').replaceChildren(); $('eventEvidence').replaceChildren();
    try {
      const data=await api('evidence',{...context(),person});
      if(revision!==state.revision || request!==state.evidence) return;
      $('evidenceStatus').textContent=`${person} · ${human(data.total)} 个事件候选；下方展示前 20 条，人物提及最多展示 60 条。`;
      $('mentionTable').innerHTML='<table><thead><tr><th>回目</th><th>原文称呼</th><th>归一人物</th><th>消歧依据</th><th>原句</th></tr></thead><tbody>'+data.mentions.map(m=>`<tr><td>${m.chapter}</td><td>${esc(m.surface)}</td><td>${esc(m.canonical)}</td><td>${esc(m.resolution)}<small>${esc(m.recognition)}</small>${(m.alias_evidence||[]).map(e=>`<details><summary>称呼依据 · 第 ${e.chapter} 回</summary><p>${esc(e.text)}</p></details>`).join('')}</td><td>${esc(m.sentence)}</td></tr>`).join('')+'</tbody></table>';
      $('eventEvidence').innerHTML=data.events.map(e=>`<details><summary>第 ${e.chapter} 回 · ${esc(e.title)}</summary><p>${esc(e.text)}</p><ul>${e.arguments.map(a=>`<li><strong>${esc(a.role)}</strong>：${esc(a.text)}</li>`).join('')}</ul><small>章内字符范围 [${e.start}, ${e.end}) · ${esc(e.source)}</small></details>`).join('');
    } catch(error) {if(revision===state.revision && request===state.evidence) $('evidenceStatus').textContent=error.message;}
  }
  async function openReader(chunk, evidence=null) {
    const revision=state.revision, request=++state.reader;
    try {
      const result=await api('chunk',{...context(),chunk});
      if(revision!==state.revision || request!==state.reader) return;
      const c=result.chunk;
      // Python offsets count Unicode code points; Array.from preserves offsets for non-BMP text.
      const chars=Array.from(result.text);
      $('dialogTitle').textContent='第 '+c.chapter+' 回 · '+c.chapter_title;
      const start=evidence?.start??c.start,end=evidence?.end??c.end;
      $('dialogMeta').textContent=result.corpus_name+` · 章内字符范围 [${start}, ${end})`;
      $('dialogText').innerHTML=esc(chars.slice(0,start).join(''))+'<mark id="anchor">'+esc(chars.slice(start,end).join(''))+'</mark>'+esc(chars.slice(end).join(''));
      $('dialogSource').hidden=!result.source;
      if(result.source) $('dialogSource').href=result.source; else $('dialogSource').removeAttribute('href');
      $('readerDialog').showModal(); requestAnimationFrame(()=>$('anchor')?.scrollIntoView({block:'center'}));
    } catch(error) { if(revision===state.revision) notice(error.message,'error'); }
  }
  async function pollBuild(key) {
    if(state.corpus?.corpus!==key) return;
    try {
      const data=await api('job',{corpus:key});
      if(state.corpus?.corpus!==key) return;
      if(data.state==='complete') {
        state.corpus.automatic_ready=true; state.mode='auto'; $('graphMode').querySelector('[value="auto"]').disabled=false;
        $('graphMode').value='auto'; $('buildAuto').hidden=true; $('buildAuto').disabled=false;
        $('buildProgress').textContent='自动抽取完成，结果已缓存。'; ++state.revision; await runSearch(); return;
      }
      if(data.state!=='running') throw Error(data.message || '构建未完成，可重试');
      $('buildProgress').textContent=data.total?`${data.stage||'抽取中'}：${human(data.current)} / ${human(data.total)} 句`:'正在加载本地模型…';
      state.poll=setTimeout(()=>pollBuild(key),2500);
    } catch(error) { if(state.corpus?.corpus===key) { $('buildProgress').textContent=error.message; $('buildAuto').disabled=false; } }
  }
  $('searchForm').addEventListener('submit',e=>{e.preventDefault();runSearch();});
  document.querySelectorAll('[data-query]').forEach(button=>button.addEventListener('click',()=>{$('query').value=button.dataset.query;runSearch();}));
  $('loadFull').addEventListener('click',()=>loadCorpus({kind:'full'}));
  $('loadSample').addEventListener('click',()=>loadCorpus({kind:'sample'}));
  $('graphMode').addEventListener('change',()=>{state.mode=$('graphMode').value;++state.revision;clearFacts();runSearch();});
  $('chapterLimit').addEventListener('input',()=>{$('chapterLimitText').textContent='第 '+$('chapterLimit').value+' 回';});
  $('chapterLimit').addEventListener('change',()=>{++state.revision;clearFacts();runSearch();});
  $('personSelect').addEventListener('change',loadEvidence);
  $('importBtn').addEventListener('click',()=>$('fileInput').click());
  $('fileInput').addEventListener('change',async event=>{
    const file=event.target.files?.[0]; if(!file) return;
    try {
      if(file.size>6*1024*1024) throw Error('文件超过 6 MB，请分卷导入');
      const bytes=new Uint8Array(await file.arrayBuffer()); let content;
      if(bytes[0]===255&&bytes[1]===254) content=new TextDecoder('utf-16le',{fatal:true}).decode(bytes);
      else if(bytes[0]===254&&bytes[1]===255) content=new TextDecoder('utf-16be',{fatal:true}).decode(bytes);
      else { try {content=new TextDecoder('utf-8',{fatal:true}).decode(bytes);} catch {content=new TextDecoder('gb18030',{fatal:true}).decode(bytes);} }
      await loadCorpus({kind:'upload',filename:file.name,content});
    } catch(error) {notice(error.message,'error');}
    finally {event.target.value='';}
  });
  $('buildAuto').addEventListener('click',async()=>{
    const key=state.corpus?.corpus; if(!key) return;
    $('buildAuto').disabled=true;
    try {await api('build',{corpus:key});await pollBuild(key);} catch(error) {$('buildProgress').textContent=error.message;$('buildAuto').disabled=false;}
  });
  $('exportEvents').addEventListener('click',async()=>{
    const revision=state.revision; $('exportEvents').disabled=true;
    try {
      const data=await api('export',context()); if(revision!==state.revision) return;
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      const a=document.createElement('a');a.href=url;a.download='memosearch-events.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    } catch(error) {notice(error.message,'error');} finally {if(revision===state.revision) $('exportEvents').disabled=state.mode!=='auto';}
  });
  for(const id of ['directResults','assocResults','networkSvg','memoryList','memoryRelated']) {
    $(id).addEventListener('click',event=>{const target=event.target.closest('[data-open]');if(target) openReader(target.dataset.open);});
    if(id==='networkSvg') $(id).addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' ') {const target=event.target.closest('[data-open]');if(target){event.preventDefault();openReader(target.dataset.open);}}});
  }
  $('closeReader').addEventListener('click',()=>{$('readerDialog').close();++state.reader;});
  $('readerDialog').addEventListener('cancel',()=>{++state.reader;});
  $('aboutBtn').addEventListener('click',()=>$('aboutDialog').showModal());
  $('closeAbout').addEventListener('click',()=>$('aboutDialog').close());
  $('networkSvg').setAttribute('role','group');
  $('retrievalMode').addEventListener('change',runSearch);
  loadCorpus({kind:'full'});
})();
