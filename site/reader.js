(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const books = {
    sanguo: {title:'三国演义', opening:'滚滚长江东逝水，浪花淘尽英雄。是非成败转头空。青山依旧在，几度夕阳红。', name:'临江仙', examples:[
      ['刀与封侯','桃园结义后关羽请良匠打造的青龙偃月刀重多少斤？白马斩颜良之后，曹操表奏朝廷给关羽封的是什么侯？'],
      ['传国玉玺','孙坚得到的传国玉玺上刻着哪八个字，到儿子孙策急着借兵时又打算拿父亲留下的这件东西去做什么？']]},
    hongloumeng: {title:'红楼梦', opening:'看官，你道此书从何而起？说来虽近荒唐，细玩颇有趣味。', name:'甄士隐梦幻识通灵', examples:[
      ['湘云的贺礼','湘云是把哪个称呼念错了才叫黛玉取笑，后来贾母留下她给宝姐姐过完生日再走，她特意让人回去取什么来当贺礼？'],
      ['换个问法','湘云给宝钗过生日预备的礼物是什么，她早先又是把哪个称呼念走了音？'],
      ['宝玉挨打','宝玉为什么挨打？此前发生了哪些事情？']]}
  };
  function read(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  }
  function write(key, value) { try { localStorage.setItem(key,JSON.stringify(value)); } catch {} }
  const reader = read('memo-reader-id',null) || crypto.randomUUID();
  write('memo-reader-id',reader);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const state = {book:'sanguo',result:null,selected:null,busy:false,saving:false,dialogSource:null,
    lookupRun:0,paused:read('memo-reader-motion',reduced.matches),
    start:0,timer:0,history:read('memo-reader-feedback',{}),lastLink:null,linkEdits:new Map(),query:''};
  function element(tag, text, cls) {
    const e=document.createElement(tag); if(text!=null)e.textContent=text; if(cls)e.className=cls; return e;
  }
  const button = (label,fn) => {
    const b=element('button',label); b.type='button'; b.addEventListener('click',fn); return b;
  };
  function tell(message='',error=false) {
    $('status').textContent=message; $('status').classList.toggle('error',error);
  }
  function dialogTell(message='',error=false) {
    $('dialog-status').textContent=message; $('dialog-status').classList.toggle('error',error);
  }
  async function api(action,data) {
    const response = await fetch('/api/reader/'+action,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({reader,book:state.book,...data})});
    const result=await response.json();
    if(!response.ok || result.error) throw Error(result.error || '请求失败，请重试。');
    return result;
  }
  const stages={prepare:'准备',entities:'识别人物',seeds:'定位原文',routes:'扩展情景',ranking:'重排候选',cached:'复用候选'};
  function showProgress(event){
    if(!state.busy||!Object.hasOwn(stages,event.stage))return;
    $('trace-log').hidden=false;$('live-note').textContent=event.note||stages[event.stage];
    const list=$('trace-steps');
    let step=[...list.children].find(s=>s.dataset.stage===event.stage);
    if(!step){step=element('li',stages[event.stage]);step.dataset.stage=event.stage;list.append(step);}
    [...list.children].forEach(s=>s.removeAttribute('aria-current'));
    step.setAttribute('aria-current','step');
    window.readerAtlas.liveFrame(event);
    const sample=event.graph?.nodes?.find(n=>n.type==='chunk'&&n.excerpt);
    if(sample){
      $('paper').replaceChildren(element('p','候选原文 · '+chapterText(sample.chapter),'source'),
        element('blockquote',sample.excerpt.slice(0,110)),element('p','最终名次将在排序后显示。','initial-hint'));
    }
  }
  async function streamSearch(data){
    const response=await fetch('/api/reader/search',{method:'POST',
      headers:{'Content-Type':'application/json','Accept':'application/x-ndjson'},
      body:JSON.stringify({reader,book:state.book,...data})});
    if(!response.headers.get('content-type')?.includes('application/x-ndjson')){
      const json=await response.json();
      if(!response.ok||json.error)throw Error(json.error||'检索请求失败。');
      return json;
    }
    if(!response.ok||!response.body)throw Error('检索连接不可用。');
    const stream=response.body.getReader(), decode=new TextDecoder();
    let buffer='';
    try{
      for(;;){
        const {done,value}=await stream.read();
        buffer+=done?decode.decode():decode.decode(value,{stream:true});
        const lines=buffer.split('\n');
        buffer=done?'':lines.pop();
        for(const line of lines){
          if(!line.trim())continue;
          const event=JSON.parse(line);
          if(event.type==='error')throw Error(event.error||'检索中断。');
          if(event.type==='progress')showProgress(event);
          if(event.type==='result')return event.result;
        }
        if(done)throw Error('检索连接中断，请重新检索。');
      }
    }finally{stream.releaseLock();}
  }
  const idChapter = id => Number(/^ch(\d+)_/.exec(id)?.[1]) || 0;
  function chapterText(c) { return '第'+c+'回'; }
  function chunkName(c) {return chapterText(c.chapter)+' · '+c.id;}
  function markCanvas() {
    window.drawReaderField?.({busy:state.busy,paused:state.paused,hasResults:state.busy||!!state.result,
      chapter:state.selected?.chapter||0,book:state.book,onChunk:readGraphChunk});
    $('field').classList.toggle('paused',state.paused);
    document.querySelector('.atlas').classList.toggle('paused',state.paused);
    $('motion').textContent=state.paused?'▷':'Ⅱ';
    $('motion').setAttribute('aria-pressed',String(state.paused));
    const motionLabel=state.paused?'开启图谱动效':'暂停图谱动效';
    $('motion').setAttribute('aria-label',motionLabel); $('motion').title=motionLabel;
  }
  function historyList(){ return state.history[state.book]||[]; }
  function renderHistory(){
    const last=historyList().at(-1); $('history').hidden=!last;
    $('history-text').textContent=last?'已记录 · '+last.label:'';
  }
  const position=id=>chapterText(idChapter(id))+' · 第'+(Number(id.split('_').at(-1))+1)+'段';
  const weight=v=>Number(v).toFixed(2);
  // Keep edits made since the displayed search separate from its rank snapshot.
  const currentVotes=new Map();
  function weightChange(change,applied=false,undone=false){
    const panel=$('weight-change');panel.hidden=!change;panel.replaceChildren();
    if(!change)return;
    panel.dataset.kind=change.kind;
    const isLink=change.kind==='link';
    panel.append(element('h3',undone?'已撤销这次反馈':isLink?'已保存原文连接':change.kind==='reject'?'已标记这段没用':'已标记这段有用'),
      element('p',(isLink?position(change.source):change.query?'“'+change.query+'”':'标记时的提问')+' → '+position(change.target)),
      element('b',(undone?'撤销时':'标记时')+(isLink?'权重 ':'净权重 ')+weight(change.beforeWeight)+' → '+weight(change.afterWeight)));
    if(!applied)panel.append(button('按本题重查',()=>{
      if(state.busy||state.saving)return;
      $('question').value=change.query||state.query;$('ask').requestSubmit();
    }));
  }
  function renderImpacts(result){
    const impacts=result?.impacts||[],list=$('impact-list');
    $('impact-panel').hidden=!impacts.length;list.replaceChildren();
    if(!impacts.length)return;
    $('impact-note').textContent=impacts.length>1?'同一问题，比较关闭反馈与启用全部反馈后的六段结果。':'同一问题，比较关闭反馈与启用反馈后的六段结果。';
    for(const item of impacts){
      const row=element('article');row.dataset.target=item.target;row.dataset.kind=item.kind;
      const from=item.beforeRank,to=item.afterRank;
      const rank=r=>r==null?'前六外':'第 '+r+' 名';
      const movement=from===to?(to==null?'仍在前六外':'名次未变'):from==null?'新进前六':to==null?'移出前六':to<from?'上升':'下降';
      const heading=element('div',null,'impact-heading'),jump=button('读原文 ↗',()=>readGraphChunk(item.target));
      jump.setAttribute('aria-label','读原文 '+item.target);
      heading.append(element('b',position(item.target)),jump);
      const rankline=element('div',null,'impact-rank');
      rankline.append(element('span',rank(from)),element('i','→'),element('strong',rank(to)),element('small',movement));
      if(item.mechanism==='entityBridge'){
        row.append(heading,rankline,element('p','从'+position(item.source)+'经「'+item.person+'」找到'+position(item.target)),
          element('p','先前认可原文的问题：'+item.teachingQuery),element('blockquote',item.namingQuote||item.excerpt));
        list.append(row);
        continue;
      }
      const fromLabel=item.kind==='link'?position(item.source)+' → '+position(item.target):'本题 → '+position(item.target);
      const relation=item.mechanism==='targetScore'?'连接终点加分':item.kind==='link'?'沿读者连接':
        item.exactRejection?'本题标记没用，优先展示其他段落':item.exactEndorsement?'本题标记有用，优先展示这段原文':
        item.weight<0?'相近提问降低优先级':item.weight>0?'相近提问提高优先级':'正负反馈已抵消';
      row.append(heading,rankline,element('p',relation+' · '+fromLabel+' · '+(item.kind==='link'?'激活权重 ':'净权重 ')+weight(item.weight)));
      if(!item.beforeCandidate&&item.afterCandidate)row.append(element('p','这段原文由反馈补入候选。'));
      if(item.excerpt)row.append(element('blockquote',item.excerpt));
      list.append(row);
    }
  }
  function controls(){
    const busy=state.busy||state.saving;
    for(const id of ['book','mode','submit','undo'])$(id).disabled=busy;
    for(const id of ['endorse','reject','connect'])$(id).disabled=busy||!inResults(state.selected?.id);
    const id=state.selected?.id;
    const prior=state.result?.impacts?.find(i=>i.target===id&&(i.exactRejection||i.exactEndorsement));
    const vote=currentVotes.has(id)?currentVotes.get(id):prior?.exactRejection?'reject':prior?.exactEndorsement?'passage':null;
    $('endorse').setAttribute('aria-pressed',String(vote==='passage'));
    $('reject').setAttribute('aria-pressed',String(vote==='reject'));
    $('question').readOnly=busy;
    for(const b of document.querySelectorAll('#examples button'))b.disabled=busy;
    $('submit').firstChild.textContent=state.busy?'检索中 ':'检索 ';
    document.querySelector('.atlas').classList.toggle('busy',state.busy);
    $('folio-meta').textContent=state.busy?'检索中':state.result?state.result.results.length+' 段原文':state.selected?'事件出处':'卷首选读';
  }
  function inResults(id){return !!state.result?.results.some(c=>c.id===id);}
  function renderOpening(){
    const book=books[state.book]; const rule=element('i',null,'folio-rule');
    $('paper').replaceChildren(element('p','第一回','source'),element('h3',book.name),rule,
      element('blockquote',book.opening),element('span',book.title,'chapter-seal'));
    $('tabs').hidden=true; $('tabs').replaceChildren(); $('feedback-actions').hidden=true;
  }
  function renderSelected(){
    const chunk=state.selected;
    if(state.busy&&!chunk){
      $('paper').replaceChildren(element('p','本次提问','source'),element('blockquote',state.query));
      $('tabs').hidden=true;$('tabs').replaceChildren();$('feedback-actions').hidden=true;return;
    }
    if(!chunk){renderOpening();return;}
    $('paper').replaceChildren(element('p',chapterText(chunk.chapter)+'  /  '+chunk.id,'source'),
      element('h3',chunk.title||chapterText(chunk.chapter),'chapter-title'),
      element('p',chunk.text,'excerpt'),element('p','章内位置 '+chunk.start+'–'+chunk.end,'coords'));
    const fact=chunk.identityEvidence;
    if(fact?.name&&fact.quote){
      const excerpt=$('paper').querySelector('.excerpt'), box=element('aside',null,'identity-evidence');
      const name=element('strong',fact.name),quote=element('q',fact.quote);
      box.setAttribute('aria-label','原文身份线索');name.dataset.identity='name';quote.dataset.identity='quote';
      box.append(element('small','所问人物'),name,quote);
      if(fact.aliasEvidence?.length){
        const details=element('details');
        details.append(element('summary','称呼的出处'));
        for(const witness of fact.aliasEvidence){
          details.append(element('p','第'+witness.chapter+'回《'+witness.title+'》开篇写道：'),
            element('q',witness.opening+'…'));
        }
        box.append(details);
      }
      excerpt.before(box);
      const pos=chunk.text.indexOf(fact.quote);
      if(pos>=0)excerpt.replaceChildren(document.createTextNode(chunk.text.slice(0,pos)),
        element('mark',fact.quote),document.createTextNode(chunk.text.slice(pos+fact.quote.length)));
    }
    $('tabs').hidden=!state.result; $('tabs').replaceChildren(...(state.result?.results||[]).map((c,i)=>{
      const b=button(String(i+1).padStart(2,'0'),()=>selectChunk(c));
      b.title=chunkName(c); b.dataset.chunk=c.id; b.setAttribute('aria-label','证据 '+(i+1)+'，'+chunkName(c)); b.setAttribute('aria-pressed',String(c.id===chunk.id));
      const impact=state.result.impacts?.find(item=>item.target===c.id);
      if(impact&&impact.beforeRank!==impact.afterRank){
        const badge=impact.beforeRank==null?'新进':(impact.beforeRank>impact.afterRank?'↑':'↓')+Math.abs(impact.beforeRank-impact.afterRank);
        b.append(element('small',badge,'tab-delta'));
        b.title+=' · '+(impact.beforeRank==null?'反馈后进入前六':'原排第'+impact.beforeRank+'名');
        b.setAttribute('aria-label',b.getAttribute('aria-label')+'，'+b.title.split(' · ').at(-1));
      }
      return b;
    }));
    $('feedback-actions').hidden=!inResults(chunk.id);
  }
  function selectChunk(c, fromGraph=false){
    if(state.saving||state.busy)return;
    const region=fromGraph?$('node-layer'):$('tabs'),restore=region.contains(document.activeElement);
    state.selected=c;renderSelected();renderGraph();markCanvas();controls();
    if(restore)[...region.querySelectorAll('button')].find(b=>b.dataset.chunk===c.id)?.focus({preventScroll:true});
    if(fromGraph&&matchMedia('(max-width:680px)').matches) $('folio-title').scrollIntoView({block:'start',behavior:state.paused?'instant':'smooth'});
  }
  async function openExtra(id){
    if(state.saving||state.busy)return;
    const searchId=state.result?.searchId,book=state.book,lookupId=++state.lookupRun;
    try{
      const data=await api('lookup',{chapter:idChapter(id)});
      if(lookupId!==state.lookupRun||state.busy||book!==state.book||searchId!==state.result?.searchId)return;
      const chunk=data.results.find(c=>c.id===id);
      if(chunk)selectChunk(chunk,true);
    }catch(error){if(book===state.book&&searchId===state.result?.searchId)tell(error.message,true);}
  }
  function readGraphChunk(id) {
    const chunk=state.result?.results.find(row=>row.id===id);
    if(chunk) selectChunk(chunk,true);
    else openExtra(id);
  }
  function renderGraph(){
    let result=state.result;
    if(result&&state.linkEdits.size){
      const links=(result.links||[]).filter(link=>!state.linkEdits.has(link.source+'|'+link.target));
      for(const edit of state.linkEdits.values())if(edit.weight>0)links.push(edit);
      result={...result,links};
    }
    window.readerAtlas?.update({
      result,selected:state.selected?.id || null,lastLink:state.lastLink,
      paused:state.paused,book:state.book,onChunk:readGraphChunk
    });
  }
  function showField(){
    if(state.busy){$('field-label').textContent='正在检索原文';$('field-stat').textContent=((performance.now()-state.start)/1000).toFixed(1)+' s';return;}
    $('field-label').textContent=state.result?(state.result.links?.length?'检索命中 · 虚线为读者连接':'检索命中'):'全书记忆图 · 局部取样';
    $('field-stat').textContent=state.result?`${state.result.pool.length} 候选 / ${state.result.results.length} 段`:'';
  }
  function setBook(book){
    currentVotes.clear();
    state.book=book;state.result=null;state.selected=null;state.lastLink=null;state.linkEdits.clear();
    $('trace-log').hidden=true;window.readerAtlas.liveFrame(null);weightChange(null);renderImpacts(null);
    $('book').value=book;$('question').value=books[book].examples[0][1]; $('book-footer').textContent=books[book].title+' · 全 120 回';
    $('examples').replaceChildren(...books[book].examples.map(([label,query])=>button(label,()=>{$('question').value=query;$('question').focus();})));
    tell();renderSelected();renderHistory();renderGraph();showField();controls();markCanvas();
  }
  function changeNote(result){
    const slot=result.eventSlot;
    if(slot&&result.results.some(c=>c.id===slot.source)){
      const start='已保留你认可的'+position(slot.source)+'。';
      if(slot.target)return start+'另一问从'+position(slot.target)+'找回了原文：“'+slot.quote+'”';
      if(!result.association)return start;
    }
    if(result.association){
      const a=result.association;
      return '从你认可的'+position(a.source)+'，沿「'+a.person+'」找到了'+position(a.target)+'。';
    }
    const links=result.links||[];
    const added=result.added||result.pool.filter(id=>!result.basePool.includes(id));
    const intoSix=result.results.filter(c=>!(result.baseResults||[]).includes(c.id)).map(c=>c.id);
    if(!links.length){
      if(result.mode==='frozen')return '冻结记忆 · 可切换检索方式，复查同一问题。';
      if(intoSix.length)return '段落反馈生效 · 新进前六的原文来自'+intoSix.map(id=>chapterText(idChapter(id))).join('、')+'。';
      return '';
    }
    const parts=links.map(e=>{
      const entered=added.includes(e.target)?'补入候选':'已在候选';
      const rank=intoSix.includes(e.target)?'新进前六':(inResults(e.target)?'保留在前六':'位于六段之外');
      const weight=Number.isFinite(e.weight)?'，权重 '+e.weight.toFixed(2):'';
      return `${chapterText(idChapter(e.source))} → ${chapterText(idChapter(e.target))}（${entered}，${rank}${weight}）`;
    });
    return '反馈已激活 · '+parts.join('；');
  }
  async function search(event){
    event.preventDefault(); if(state.busy||state.saving)return;
    const query=$('question').value.trim(); if(!query){$('question').focus();return;}
    const mode=$('mode').value;
    currentVotes.clear();
    state.lookupRun++;state.busy=true;state.start=performance.now();state.result=null;state.selected=null;state.lastLink=null;state.linkEdits.clear();state.query=query;
    $('trace-steps').replaceChildren();$('live-note').textContent='正在连接检索服务…';$('trace-log').hidden=false;
    window.readerAtlas.liveFrame({stage:'connect'});weightChange(null);renderImpacts(null);
    tell('正在查找可核对的原文。');renderSelected();renderGraph();controls();showField();markCanvas();
    state.timer=setInterval(showField,140);
    try{
      const result=await streamSearch({query,mode});
      state.result=result;state.selected=result.results[0]||null;
      renderImpacts(result);
      const last=historyList().at(-1)?.change;
      if(last&&result.impacts?.some(i=>i.kind===last.kind&&i.target===last.target&&i.source===last.source))weightChange(last,true);
      $('live-note').textContent=$('trace-steps').querySelector('[data-stage="cached"]')?'本次复用了同题原文候选，已重新核对读者反馈。':'本次检索路径';
      const elapsed=Number(result.seconds);
      tell(changeNote(result) || (result.results.length?`检索完成 · ${Number.isFinite(elapsed)?elapsed.toFixed(2)+' 秒 · ':''}选择片段可核读原文。`:'未找到匹配的原文。'));
    }catch(error){tell(error.message,true);$('live-note').textContent='本次检索中断';}
    finally{clearInterval(state.timer);state.busy=false;window.readerAtlas.liveFrame(null);controls();renderSelected();renderGraph();showField();markCanvas();}
  }
  function setSaving(on){
    state.saving=on;controls();
    for(const b of $('link-dialog').querySelectorAll('button,input'))b.disabled=on;
  }
  function showFeedbackChange(change,undone=false){
    if(!change)return;
    weightChange(change,false,undone);
    window.readerAtlas.showFeedback(change);
  }
  function applyLinkChange(change,chunk){
    if(change?.kind!=='link'||change.query!==state.query||!state.result)return;
    const key=change.source+'|'+change.target;
    const edit={source:change.source,target:change.target,weight:change.afterWeight,
      beforeWeight:change.beforeWeight,chunk:chunk||state.linkEdits.get(key)?.chunk};
    state.linkEdits.set(key,edit);state.lastLink=edit;
  }
  async function submitFeedback(kind,target){
    if(state.saving||state.busy||!state.result)return;
    const source=kind==='link'?state.dialogSource:state.selected;
    if(!source||!inResults(source.id))return;
    setSaving(true);
    try{
      const result=await api('feedback',{kind,source:source.id,target:target.id,searchId:state.result.searchId,requestId:crypto.randomUUID()});
      if(kind!=='link'&&result.decision)currentVotes.set(target.id,result.decision.after);
      const label=kind==='link'?position(source.id)+' → '+position(target.id):position(target.id)+(kind==='reject'?'没用':'有用');
      const list=historyList();
      const change={...result.change,decisionAfter:result.decision?.after,query:result.change.query||state.query};
      if(!list.some(item=>item.id===result.feedbackId)&&result.active!==false){
        state.history[state.book]=[...list,{id:result.feedbackId,label,change}].slice(-40);write('memo-reader-feedback',state.history);
      }
      applyLinkChange(change,target);
      $('link-dialog').close();renderHistory();renderGraph();
      showFeedbackChange(change);
      if(kind==='link')$('field-label').textContent='检索命中 · 虚线为已确认连接';
      tell('已记录“'+label+'”。换个问法再检索，可查看反馈是否激活。');
    }catch(error){if($('link-dialog').open)dialogTell(error.message,true);else tell(error.message,true);}
    finally{setSaving(false);}
  }
  async function undo(){
    if(state.saving||state.busy)return;
    const list=historyList(), last=list.at(-1);if(!last)return;
    setSaving(true);
    try{
      const receipt=await api('undo',{feedbackId:last.id});
      const decision=receipt.decision,change=receipt.change&&{...receipt.change,decisionAfter:decision?.after};
      if(change?.query===state.query&&change.kind!=='link'&&decision)currentVotes.set(change.target,decision.after);
      state.history[state.book]=list.slice(0,-1);write('memo-reader-feedback',state.history);
      applyLinkChange(change);
      weightChange(null);renderImpacts(null);renderHistory();renderGraph();showField();
      showFeedbackChange(change,true);tell('已撤销这次反馈。再次检索可查看更新后的结果。');
    }catch(error){tell(error.message,true);}finally{setSaving(false);}
  }
  function renderTargets(chunks){
    const source=state.dialogSource;
    $('targets').replaceChildren(...chunks.filter(c=>c.id!==source?.id).map(c=>{
      const section=element('div',null,'target'), b=button('连接这段',()=>submitFeedback('link',c));
      b.setAttribute('aria-label','连接这段 '+c.id);
      section.append(element('b',chunkName(c)),element('p',c.text),b);return section;
    }));
  }
  function dialogTab(lookup){
    state.lookupRun++;
    $('show-results').setAttribute('aria-pressed',String(!lookup));$('show-lookup').setAttribute('aria-pressed',String(lookup));
    $('lookup').hidden=!lookup;dialogTell(lookup?'指定回目后查找原文。':'选择一段与起点共同作证的原文。');
    renderTargets(lookup?[]:state.result.results);
  }
  async function lookup(event){
    event.preventDefault();if(state.saving)return;
    const seq=++state.lookupRun;const chapter=Number($('chapter').value), keyword=$('keyword').value.trim();
    renderTargets([]);dialogTell('正在读取第'+chapter+'回…');
    try{
      const {results}=await api('lookup',{chapter,keyword});
      if(seq!==state.lookupRun||!$('link-dialog').open)return;
      renderTargets(results);const n=results.filter(c=>c.id!==state.dialogSource?.id).length;
      dialogTell(n?'可供连接的原文共 '+n+' 段。':'这一回没有符合条件的其他片段。');
    }catch(error){if(seq===state.lookupRun)dialogTell(error.message,true);}
  }
  $('connect').addEventListener('click',()=>{
    state.dialogSource=state.selected;$('keyword').value='';$('chapter').value=state.selected.chapter;
    $('source-note').textContent='起点 '+chunkName(state.selected)+'。选择终点后，将保存一条有方向的读者连接。';
    dialogTab(false);$('link-dialog').showModal();
  });
  $('close-dialog').addEventListener('click',()=>$('link-dialog').close());
  $('link-dialog').addEventListener('cancel',e=>{if(state.saving)e.preventDefault();});
  $('link-dialog').addEventListener('close',()=>{state.lookupRun++;state.dialogSource=null;});
  $('show-lookup').addEventListener('click',()=>dialogTab(true));$('show-results').addEventListener('click',()=>dialogTab(false));
  $('lookup').addEventListener('submit',lookup);$('undo').addEventListener('click',undo);
  $('endorse').addEventListener('click',()=>submitFeedback('passage',state.selected));
  $('reject').addEventListener('click',()=>submitFeedback('reject',state.selected));
  $('book').addEventListener('change',()=>setBook($('book').value));
  $('mode').addEventListener('change',()=>{if(state.result)tell('已选择新的检索方式，点击检索以更新结果。');});
  $('ask').addEventListener('submit',search);$('question').addEventListener('keydown',e=>{
    if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();$('ask').requestSubmit();}
  });
  $('motion').addEventListener('click',()=>{state.paused=!state.paused;write('memo-reader-motion',state.paused);renderGraph();markCanvas();});
  reduced.addEventListener('change',e=>{if(e.matches){state.paused=true;renderGraph();markCanvas();}});
  setBook('sanguo');
})();
