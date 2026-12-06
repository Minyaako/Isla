(() => {
  'use strict';
  const field = document.getElementById('field');
  if (!field) return;
  const NS = 'http://www.w3.org/2000/svg';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const kind = {entity:'人物',event:'情景',chunk:'原文'};
  const edgeKind = {mention:'提及',participant:'参与',evidence:'出处',association:'跨回关联',reader:'读者连接'};
  const edgeLabel=e=>e.type==='participant'?'参与情景':e.label||edgeKind[e.type]||'关联';
  const clamp = (x,lo,hi) => Math.max(lo,Math.min(x,hi));
  function el(tag,cls,text) {
    const x=document.createElement(tag);
    if(cls)x.className=cls;
    if(text!=null)x.textContent=text;
    return x;
  }
  function svg(tag,attrs={}) {
    const x=document.createElementNS(NS,tag);
    for(const [k,v] of Object.entries(attrs))x.setAttribute(k,v);
    return x;
  }
  function btn(text,action,label) {
    const x=el('button',null,text);
    x.type='button';x.addEventListener('click',action);
    if(label){x.setAttribute('aria-label',label);x.title=label;}
    return x;
  }
  function short(s,len) {s=String(s||'');return s.length>len?s.slice(0,len)+'…':s;}
  function chapter(id) {return Number(/^ch(\d+)_/.exec(id)?.[1])||0;}
  const map=svg('svg',{class:'at-map',role:'group','aria-label':'本次检索的局部记忆图'});
  const defs=svg('defs');
  for(const [key,tint] of [['person','#8ed29e'],['episode','#e0b67c'],['passage','#95c3cf']]){
    const gradient=svg('radialGradient',{id:'at-mist-'+key});
    gradient.append(svg('stop',{offset:0,'stop-color':tint,'stop-opacity':'.15'}),
      svg('stop',{offset:'.5','stop-color':tint,'stop-opacity':'.055'}),
      svg('stop',{offset:1,'stop-color':tint,'stop-opacity':0}));
    defs.append(gradient);
  }
  const arrow=svg('marker',{id:'at-direction',viewBox:'0 0 8 8',refX:8,refY:4,markerWidth:5,markerHeight:5,orient:'auto',markerUnits:'userSpaceOnUse'});
  arrow.append(svg('path',{d:'M0 0 8 4 0 8 2 4 Z',fill:'#f6c884'}));defs.append(arrow);
  const camera=svg('g');
  const mistLayer=svg('g',{'aria-hidden':'true'}),wireLayer=svg('g'),lightLayer=svg('g',{'aria-hidden':'true'}),starLayer=svg('g');
  camera.append(mistLayer,wireLayer,lightLayer,starLayer);map.append(defs,camera);
  const legend=el('div','at-legend');
  for(const name of ['entity','event','chunk']){
    const item=el('span');item.append(el('i','at-key-'+name),document.createTextNode(kind[name]));legend.append(item);
  }
  const tools=el('div','at-toolbar');
  tools.append(btn('−',()=>zoom(.8),'缩小图谱'),btn('＋',()=>zoom(1.25),'放大图谱'));
  const fit=btn('全图',finish,'跳到全图');fit.className='at-fit';tools.append(fit);
  const player=el('section','at-player');
  player.setAttribute('aria-label','联想路径回放');
  const ruler=el('div','at-ruler'), row=el('div','at-player-main'),caption=el('div','at-caption');
  const title=el('b'),subtitle=el('span');caption.append(title,subtitle);
  const playTools=el('div','at-play-tools');
  const play=btn('暂停',togglePlay),again=btn('重播',replay),overview=btn('跳到全图',finish);
  playTools.append(play,again,overview);row.append(caption,playTools);
  const inspect=el('div','at-inspect'),inspectText=el('span','at-inspect-text'),inspectActions=el('div','at-play-tools');
  inspect.append(inspectText,inspectActions);inspect.hidden=true;
  player.append(ruler,row,inspect);
  field.append(map,legend,tools);field.after(player);
  function visible(on){map.style.display=on?'':'none';legend.hidden=tools.hidden=player.hidden=!on;field.classList.toggle('atlas-open',on);}
  visible(false);

  let state={},data=null,sceneIndex=-1,scenes=[],elapsed=0,total=0,playing=false,lastFrame=0,raf=0;
  let dimensions={w:780,h:380},view={x:390,y:190,k:1},dest={...view},manual=null,chosen=null,observedFeedback='';
  let nodes=new Map(),edges=[],points=new Map(),nodeElements=new Map(),edgeElements=[],lights=[];
  let drag=null;

  function readGraph(result,lastLink){
    const graph=result.graph||{}, ns=new Map(), es=[], seen=new Set();
    const put=n=>{if(n?.id && kind[n.type])ns.set(n.id,{...ns.get(n.id),...n});};
    (graph.nodes||[]).forEach(put);
    const byChunk=new Map([...ns.values()].filter(n=>n.type==='chunk').map(n=>[n.chunkId||n.id.slice(2),n.id]));
    function addChunk(id,details={}) {
      if(!id)return null;
      const nid=byChunk.get(id)||'c:'+id, n=ns.get(nid);
      put({id:nid,type:'chunk',chapter:chapter(id),label:'第'+chapter(id)+'回',...n,...details,chunkId:id});
      byChunk.set(id,nid);return nid;
    }
    result.results.forEach((c,i)=>addChunk(c.id,{rank:i+1,chapter:c.chapter,excerpt:c.text,label:'第'+c.chapter+'回'}));
    function addEdge(e){
      if(!e||e.source===e.target||!ns.has(e.source)||!ns.has(e.target))return;
      const key=e.type+'|'+e.source+'|'+e.target;
      if(!seen.has(key)){es.push({...e});seen.add(key);}
    }
    (graph.edges||[]).forEach(addEdge);
    const slot=result.eventSlot;
    if(slot?.target){
      const source=addChunk(slot.source),target=addChunk(slot.target);
      const a='e:'+slot.sourcePerson,b='e:'+slot.person;
      for(const [id,label] of [[a,slot.sourcePerson],[b,slot.person]]){
        if(!ns.has(id))put({id,type:'entity',label});
      }
      put({id:slot.eventId,type:'event',label:slot.verb,excerpt:slot.quote,
        chunkId:slot.target,chapter:chapter(slot.target)});
      addEdge({source:a,target:source,type:'mention',label:'已确认原文提及'});
      if(a!==b)addEdge({source:a,target:b,type:'association',label:'同一人物的称呼'});
      addEdge({source:b,target:slot.eventId,type:'participant',label:'事件参与者'});
      addEdge({source:slot.eventId,target,type:'evidence',label:'事件出处'});
    }
    if(result.association){
      const a=result.association, person='e:'+a.person;
      if(!ns.has(person))put({id:person,type:'entity',label:a.person});
      for(const cid of [a.source,a.target]){
        const chunk=addChunk(cid);
        const form=cid===a.source&&a.sourcePerson?'e:'+a.sourcePerson:person;
        if(form!==person){
          if(!ns.has(form))put({id:form,type:'entity',label:a.sourcePerson});
          addEdge({source:form,target:person,type:'association',label:'同一人的姓名与字'});
        }
        if(!es.some(e=>e.type==='mention'&&[e.source,e.target].includes(chunk)&&[e.source,e.target].includes(form))){
          addEdge({source:form,target:chunk,type:'mention',label:cid===a.target&&a.namingQuote?'原文姓名记载':'原文提及'});
        }
      }
    }
    const reader=(result.links||[]).filter(e=>!lastLink||e.source!==lastLink.source||e.target!==lastLink.target);
    if(lastLink&&lastLink.weight!==0)reader.push(lastLink);
    if(lastLink?.weight===0){
      addChunk(lastLink.source);
      addChunk(lastLink.target,lastLink.chunk?{excerpt:lastLink.chunk.text}:undefined);
    }
    reader.forEach(e=>{
      const s=addChunk(e.source), t=addChunk(e.target,e.chunk?{excerpt:e.chunk.text}:undefined);
      addEdge({source:s,target:t,type:'reader',label:'读者确认的连接',weight:e.weight,beforeWeight:e.beforeWeight});
    });
    for(const impact of result.impacts||[]){
      const n=ns.get(byChunk.get(impact.target));
      if(n)n.impact=impact;
    }
    ns.forEach(n=>{if(n.type==='chunk')n.chunkId=n.chunkId||n.id.slice(2);n.degree=0;});
    es.forEach(e=>{ns.get(e.source).degree++;ns.get(e.target).degree++;});
    return [ns,es];
  }
  const nodeLabel=n=>String(n.label||n.chunkId||n.id);
  const adjacent=id=>edges.filter(e=>e.source===id||e.target===id);
  const other=(e,id)=>e.source===id?e.target:e.source;
  const places=ids=>ids.map(id=>nodes.get(id)).filter(Boolean);
  function getScenes(){
    const all=[...nodes.values()], steps=[];
    const seeds=all.filter(n=>n.seed).sort((a,b)=>Number(b.type==='entity')-Number(a.type==='entity'));
    const associations=edges.filter(e=>e.type==='association'&&nodes.get(e.source)?.type==='event'&&nodes.get(e.target)?.type==='event');
    const recorded=(state.result?.graph?.pathways||[]).find(p=>nodes.has(p.source)&&nodes.has(p.target));
    const bridge=associations.find(e=>e.source===recorded?.source&&e.target===recorded?.target)||associations[0];
    const feedback=edges.find(e=>e.type==='reader');
    const ranks=all.filter(n=>n.rank).sort((a,b)=>a.rank-b.rank);
    function add(name,note,focus,active,duration){
      const ids=[...new Set(focus)].filter(id=>nodes.has(id));
      if(ids.length)steps.push({name,note,focus:ids,active:new Set(active||ids),duration});
    }
    if(seeds.length){
      const featured=seeds.slice(0,2).map(n=>n.id);
      const neighbors=adjacent(featured[0]).slice(0,3).map(e=>other(e,featured[0]));
      add('检索起点','这道题先唤起了'+seeds.slice(0,3).map(n=>'“'+short(nodeLabel(n),12)+'”').join('、')+'。',[...featured,...neighbors],[...featured,...neighbors],3500);
    }
    if(bridge){
      const ends=[bridge.source,bridge.target], [a,b]=places(ends);
      const evidence=recorded?[recorded.sourceChunk,recorded.targetChunk].map(id=>'c:'+id).filter(id=>nodes.has(id)):
        ends.flatMap(id=>adjacent(id).filter(e=>e.type==='evidence').slice(0,1).map(e=>other(e,id)));
      const people=(recorded?.sharedPeople||[]).filter(id=>nodes.has(id));
      const route=[a,b].map(n=>n.chapter?'第'+n.chapter+'回':short(nodeLabel(n),10)).join(' → ');
      const detail=(people.length?'沿共同人物“'+places(people).map(nodeLabel).join('、')+'”找到另一回的事件。':'图中记录了这两个事件之间的跳转。')+route+'（关联候选）';
      add('跨回情景',detail,[...ends,...people],[...ends,...people,...evidence],4750);
      if(evidence.length){
        add('回到事件出处',places(evidence).map(n=>nodeLabel(n)).join('、'),[...evidence,bridge.target],[...evidence,...ends],3150);
      }
    }else{
      const observed=edges.find(e=>e.type==='evidence')||edges[0];
      if(observed){
        const pair=[observed.source,observed.target];
        add(edgeKind[observed.type]||'原文关联',places(pair).map(n=>short(nodeLabel(n),15)).join(' · '),pair,pair,4000);
      }
    }
    const recalled=state.result?.association;
    const slot=state.result?.eventSlot;
    if(slot?.target){
      const route=['c:'+slot.source,'e:'+slot.sourcePerson,'e:'+slot.person,slot.eventId,'c:'+slot.target];
      add('事件证据补位',slot.quote,[...new Set(route)],route,4200);
    }
    if(recalled){
      const path=[...new Set(['c:'+recalled.source,'e:'+(recalled.sourcePerson||recalled.person),
        'e:'+recalled.person,'c:'+recalled.target])];
      add('从已读到新证据','从你认可的第'+chapter(recalled.source)+'回，沿「'+recalled.person+
        '」找到第'+chapter(recalled.target)+'回的原文。',path,path,4200);
    }
    if(feedback){
      const pair=[feedback.source,feedback.target];
      const chapters=places(pair).map(n=>'第'+n.chapter+'回').join(' → ');
      add('读者连接',chapters+(Number.isFinite(feedback.weight)?' · 权重 '+feedback.weight.toFixed(2):''),pair,pair,3350);
    }
    add('原文落点',ranks.length+' 段检索结果 · 选择节点可核对原文',ranks.map(n=>n.id),all.map(n=>n.id),3100);
    return steps;
  }

  // A deterministic spring layout uses the actual typed edges to form local neighborhoods.
  // Anchors keep multiple passages from a single chapter distinguishable across replays.
  function layout(){
    const {w,h}=dimensions;
    const ns=[...nodes.values()].sort((a,b)=>a.id.localeCompare(b.id));
    const n=ns.length;if(!n)return;
    const xPad=w<500?34:58, top=48, bottom=h-42;
    const anchors=new Map(),ps=new Map();
    const chunks=ns.filter(x=>x.type==='chunk').sort((a,b)=>(a.chapter||0)-(b.chapter||0)||a.id.localeCompare(b.id));
    chunks.forEach((item,i)=>{
      const a=2*Math.PI*i/chunks.length-.75*Math.PI;
      anchors.set(item.id,{x:w*.5+Math.cos(a)*(w*.5-xPad-19)*.87,y:(top+bottom)/2+Math.sin(a)*(bottom-top)*.41});
    });
    ns.forEach((item,i)=>{
      const a=i*2.399963, anchor=anchors.get(item.id);
      ps.set(item.id,anchor?{...anchor}:{x:w*(.5+.19*Math.cos(a)),y:h*(.5+.18*Math.sin(a))});
    });
    const spacing=clamp(Math.sqrt(w*h/n)*.46,36,96);
    for(let iter=0;iter<150;iter++){
      const forces=new Map(ns.map(n=>[n.id,{x:0,y:0}]));
      for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){
        const a=ns[i],b=ns[j],p=ps.get(a.id),q=ps.get(b.id);
        let dx=p.x-q.x,dy=p.y-q.y;if(Math.abs(dx)+Math.abs(dy)<.01){dx=.5;dy=.2;}
        const d=Math.max(1,Math.hypot(dx,dy)), k=Math.min(7,spacing*spacing*.17/(d*d))*spacing/d;
        const f=forces.get(a.id),g=forces.get(b.id);f.x+=dx*k;f.y+=dy*k;g.x-=dx*k;g.y-=dy*k;
      }
      edges.forEach(e=>{
        const p=ps.get(e.source),q=ps.get(e.target),dx=q.x-p.x,dy=q.y-p.y,d=Math.max(1,Math.hypot(dx,dy));
        const spring=(d-spacing*(e.type==='association'?2.2:1.18))*.035/d;
        const f=forces.get(e.source),g=forces.get(e.target);f.x+=dx*spring;f.y+=dy*spring;g.x-=dx*spring;g.y-=dy*spring;
      });
      ns.forEach(item=>{
        const p=ps.get(item.id),f=forces.get(item.id),a=anchors.get(item.id);
        f.x+=(a?a.x-p.x:w*.5-p.x)*(a?.042:.024);f.y+=(a?a.y-p.y:h*.5-p.y)*(a?.042:.024);
        const step=1-iter/200;
        p.x=clamp(p.x+clamp(f.x,-9,9)*step,xPad,w-xPad);
        p.y=clamp(p.y+clamp(f.y,-7,7)*step,top,bottom);
      });
    }
    points=ps;
  }
  function frameFor(ids){
    const {w,h}=dimensions,ps=ids.map(i=>points.get(i)).filter(Boolean);
    if(!ps.length)return{x:w/2,y:h/2,k:1};
    const xs=ps.map(p=>p.x),ys=ps.map(p=>p.y);
    const loX=Math.min(...xs),hiX=Math.max(...xs),loY=Math.min(...ys),hiY=Math.max(...ys);
    return {x:(loX+hiX)/2,y:(loY+hiY)/2,k:clamp(Math.min(w/(hiX-loX+145),h/(hiY-loY+116)),.94,w<500?1.42:1.72)};
  }
  function makeDrawing(){
    mistLayer.replaceChildren();wireLayer.replaceChildren();starLayer.replaceChildren();lightLayer.replaceChildren();
    nodeElements=new Map();edgeElements=[];lights=[];
    edges.forEach(e=>{
      const a=points.get(e.source),b=points.get(e.target);
      const dx=b.x-a.x,dy=b.y-a.y,curve=e.type==='reader'?.24:e.type==='association'?.10:.045;
      const c={x:(a.x+b.x)/2-dy*curve,y:(a.y+b.y)/2+dx*curve};
      const directed=e.type==='reader'||e.type==='association';
      const distance=Math.max(1,Math.hypot(b.x-c.x,b.y-c.y));
      const tip=directed?{x:b.x-8*(b.x-c.x)/distance,y:b.y-8*(b.y-c.y)/distance}:b;
      const path=svg('path',{class:'at-edge','data-type':e.type,d:`M${a.x},${a.y} Q${c.x},${c.y} ${tip.x},${tip.y}`});
      if(directed)path.setAttribute('marker-end','url(#at-direction)');
      let label=edgeLabel(e);
      if(e.type==='reader'&&Number.isFinite(e.weight)){
        path.style.strokeWidth=1.7+Math.min(3,e.weight)*1.2;
        path.dataset.weight=e.weight;path.dataset.source=e.source;path.dataset.target=e.target;
        label+=' · 权重 '+(Number.isFinite(e.beforeWeight)?e.beforeWeight.toFixed(2)+' → ':'')+e.weight.toFixed(2);
      }
      const text=svg('title');text.textContent=label;path.append(text);
      wireLayer.append(path);edgeElements.push({e,path,a,b,c});
    });
    nodes.forEach(n=>{
      const p=points.get(n.id),chunk=n.type==='chunk',event=n.type==='event';
      const group=svg('g',{class:'at-node','data-type':n.type,'data-id':n.id,transform:`translate(${p.x} ${p.y})`,
        role:'button',tabindex:0,'aria-label':kind[n.type]+' '+nodeLabel(n)+(n.chunkId?' '+n.chunkId:'')});
      const hit=svg('circle',{r:15,fill:'transparent'}), halo=svg('circle',{r:n.seed?14:10,class:'at-halo'});
      const ring=svg('circle',{r:11,class:'at-cursor'});
      const core=chunk?svg('rect',{x:-4.2,y:-3.5,width:8.4,height:7,rx:.6,class:'at-core'}):
        event?svg('path',{d:'M0,-5 L5,0 0,5 -5,0 Z',class:'at-core'}):svg('circle',{r:n.seed?5.1:3.8,class:'at-core'});
      const dot=svg('circle',{r:chunk?1:1.65,class:'at-center'});
      const lab=svg('text',{class:'at-label',y:19,'text-anchor':'middle'});
      lab.textContent=short(nodeLabel(n),chunk?10:9);
      group.append(hit,halo,ring,core,dot,lab);
      if(n.impact||n.rank){
        const rank=svg('text',{class:'at-rank',x:8,y:-6});
        if(n.impact){
          group.classList.add('at-affected');
          if(n.impact.kind==='reject')group.classList.add('at-suppressed');
          const {beforeRank:before,afterRank:after}=n.impact;
          rank.textContent=before===after?(after?'第'+after+'名':'前六外'):(before||'六外')+'→'+(after||'六外');
        }else rank.textContent=String(n.rank).padStart(2,'0');
        group.append(rank);
      }
      const tooltip=svg('title');tooltip.textContent=kind[n.type]+' · '+nodeLabel(n)+(n.excerpt?'\n'+short(n.excerpt,60):'');group.append(tooltip);
      group.addEventListener('click',ev=>{ev.stopPropagation();select(n);});
      group.addEventListener('keydown',ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();select(n);}});
      nodeElements.set(n.id,{group,lab});starLayer.append(group);
    });
  }
  function paintScene(){
    if(!data||sceneIndex<0)return;
    const sc=scenes[sceneIndex],all=sceneIndex===scenes.length-1;
    const active=manual?new Set([manual,...adjacent(manual).map(e=>other(e,manual))]):sc.active;
    mistLayer.replaceChildren();
    const halos=manual?[manual]:all?[...nodes.values()].filter(n=>n.type==='event'&&n.origin).slice(0,3).map(n=>n.id):sc.focus.slice(0,4);
    for(const id of halos){
      const p=points.get(id),type=nodes.get(id).type;
      const key=type==='event'?'episode':type==='entity'?'person':'passage';
      mistLayer.append(svg('ellipse',{cx:p.x,cy:p.y,rx:95,ry:64,fill:'url(#at-mist-'+key+')'}));
    }
    const labelBounds=[];
    const sorted=[...nodes.values()].sort((a,b)=>{
      const pri=n=>(n.id===manual?1000:0)+(n.chunkId===chosen?200:0)+(sc.focus.includes(n.id)?50:0)+(n.rank?20:0)+(n.seed?12:0)+Math.min(8,n.degree);
      return pri(b)-pri(a);
    });
    sorted.forEach(n=>{
      const {group,lab}=nodeElements.get(n.id),included=active.has(n.id);
      const strong=n.id===manual||(!manual&&n.type==='chunk'&&n.chunkId===chosen);
      group.style.opacity=included?'1':manual||!all?'.18':'.64';
      group.classList.toggle('active',strong);
      group.setAttribute('aria-pressed',String(strong));
      const p=points.get(n.id),width=lab.textContent.length*12+5;
      const candidates=[19,-11,30];
      const label=candidates.find(y=>{
        const rect={l:p.x-width/2,r:p.x+width/2,t:p.y+y-12,b:p.y+y+2};
        if(!included||(!all&&!manual&&!sc.focus.includes(n.id)&&labelBounds.length>5))return false;
        if(labelBounds.some(box=>box.l<rect.r&&box.r>rect.l&&box.t<rect.b&&box.b>rect.t))return false;
        labelBounds.push(rect);return true;
      });
      lab.style.display=label?'':'none';lab.setAttribute('y',label||19);
    });
    lightLayer.replaceChildren();lights=[];
    edgeElements.forEach(item=>{
      const {e,path}=item,included=active.has(e.source)&&active.has(e.target);
      path.style.opacity=included?(e.type==='association'||e.type==='reader'?'.94':'.66'):'.12';
      if(included && lights.length<15 && playing && !reduced.matches){
        const dot=svg('circle',{r:e.type==='reader'||e.type==='association'?2.8:1.7,class:'at-photon'});
        if(['reader','association'].includes(e.type))dot.style.fill='#ffd48e';
        lightLayer.append(dot);lights.push({...item,dot});
      }
    });
    if(manual)dest=frameFor([manual,...adjacent(manual).slice(0,4).map(e=>other(e,manual))]);
    else dest=all?{x:dimensions.w/2,y:dimensions.h/2,k:1}:frameFor(sc.focus);
    if(reduced.matches||state.paused)view={...dest};
    if(manual){
      const n=nodes.get(manual);
      title.textContent=kind[n.type]+' · '+nodeLabel(n);
      subtitle.textContent=(!state.paused&&!reduced.matches&&elapsed<total)?
        '局部关系 · 继续播放可回到分镜。':'局部关系 · 收起后返回当前分镜。';
    }else{
      title.textContent=sc.name;subtitle.textContent=sc.note;
    }
    play.textContent=playing?'暂停':'继续';play.disabled=elapsed>=total||state.paused||reduced.matches;
    renderCamera();
  }
  function renderCamera(){
    camera.setAttribute('transform',`translate(${dimensions.w/2} ${dimensions.h/2}) scale(${view.k}) translate(${-view.x} ${-view.y})`);
  }
  function setInspect(n){
    inspect.hidden=!n;if(!n)return;
    const neighbors=adjacent(n.id);
    const relations=neighbors.slice(0,3).map(e=>edgeLabel(e)+' · '+short(nodeLabel(nodes.get(other(e,n.id))),13));
    inspectText.textContent=kind[n.type]+'　'+nodeLabel(n)+(n.excerpt?'　“'+short(n.excerpt.trim(),48)+'”':'')+(relations.length?'　'+relations.join(' / '):'');
    inspectActions.replaceChildren();
    const refs=[...new Set([...(n.chunkId?[n.chunkId]:[]),...neighbors.map(e=>nodes.get(other(e,n.id))).filter(t=>t.chunkId).map(t=>t.chunkId)])];
    refs.slice(0,2).forEach(id=>inspectActions.append(btn('读第'+chapter(id)+'回',()=>state.onChunk?.(id),'读原文 '+id)));
    inspectActions.append(btn('收起',()=>{manual=null;setInspect(null);paintScene();request();}));
  }
  function select(n){
    if(!data)return;
    playing=false;manual=n.id;paintScene();setInspect(n);request();
    if(n.type==='chunk'&&n.chunkId)state.onChunk?.(n.chunkId);
  }
  function sceneAt(ms){
    let end=0;
    for(let i=0;i<scenes.length;i++){end+=scenes[i].duration;if(ms<end)return i;}
    return scenes.length-1;
  }
  function updateProgress(){
    let offset=0;
    [...ruler.children].forEach((b,i)=>{
      const fraction=clamp((elapsed-offset)/scenes[i].duration,0,1);
      b.firstChild.style.transform='scaleX('+fraction+')';b.setAttribute('aria-current',i===sceneIndex?'step':'false');
      offset+=scenes[i].duration;
    });
  }
  function request(){if(!raf)raf=requestAnimationFrame(tick);}
  function tick(now){
    raf=0;if(!data)return;
    const dt=lastFrame?Math.min(100,now-lastFrame):0;lastFrame=now;
    if(playing&&!document.hidden){
      elapsed=Math.min(total,elapsed+dt);
      const next=sceneAt(elapsed);if(next!==sceneIndex){sceneIndex=next;paintScene();}
      if(elapsed>=total){playing=false;paintScene();}
    }
    const moving=Math.abs(dest.x-view.x)+Math.abs(dest.y-view.y)+Math.abs(dest.k-view.k)*150>.4;
    if(moving){
      const a=reduced.matches||state.paused||!playing?1:1-Math.exp(-dt/270);
      view={x:view.x+(dest.x-view.x)*a,y:view.y+(dest.y-view.y)*a,k:view.k+(dest.k-view.k)*a};renderCamera();
    }
    for(let i=0;i<lights.length;i++){
      const {a,b,c,dot}=lights[i],t=((elapsed/2350+i*.397)%1),s=1-t;
      dot.setAttribute('cx',s*s*a.x+2*s*t*c.x+t*t*b.x);dot.setAttribute('cy',s*s*a.y+2*s*t*c.y+t*t*b.y);
    }
    updateProgress();
    if((playing||moving)&&!document.hidden)request();
  }
  function seek(i,run){
    if(!data||!scenes[i])return;
    manual=null;setInspect(null);sceneIndex=i;
    elapsed=scenes.slice(0,i).reduce((v,s)=>v+s.duration,0);
    playing=Boolean(run)&&!state.paused&&!reduced.matches;lastFrame=0;paintScene();updateProgress();request();
  }
  function replay(){seek(0,true);}
  function finish(){
    if(!data)return;
    seek(scenes.length-1,false);elapsed=total;paintScene();updateProgress();request();
  }
  function pause(flag){
    if(!data)return;
    if(flag){playing=false;paintScene();lastFrame=0;}
    else if(!state.paused&&!reduced.matches&&elapsed<total){manual=null;setInspect(null);playing=true;lastFrame=0;paintScene();request();}
  }
  function togglePlay(){pause(playing);}
  function zoom(factor){
    if(!data)return;
    playing=false;paintScene();dest={...view,k:clamp(view.k*factor,.65,3)};request();
  }
  function size(){
    if(!data)return;
    const box=field.getBoundingClientRect();
    dimensions={w:Math.max(220,box.width),h:Math.max(190,box.height)};
    map.setAttribute('viewBox',`0 0 ${dimensions.w} ${dimensions.h}`);
    layout();makeDrawing();paintScene();request();
  }
  function update(next){
    const old=state, key=next.result?.searchId || next.result;
    const linkKey=next.lastLink?[next.lastLink.source,next.lastLink.target,next.lastLink.weight].join('|'):'';
    const rebuild=data!==key||observedFeedback!==linkKey;
    state=next;chosen=next.selected;
    if(old.book!==next.book||(old.result?.searchId!==next.result?.searchId))hideFeedback();
    if(feedbackState&&next.paused!==old.paused)syncFeedbackMotion();
    if(!next.result){
      data=null;playing=false;manual=null;observedFeedback='';cancelAnimationFrame(raf);raf=0;
      sceneIndex=-1;setInspect(null);visible(false);
      wireLayer.replaceChildren();lightLayer.replaceChildren();starLayer.replaceChildren();return;
    }
    if(rebuild){
      data=key;observedFeedback=linkKey;
      [nodes,edges]=readGraph(next.result,next.lastLink);scenes=getScenes();
      if(!scenes.length){visible(false);data=null;return;}
      total=scenes.reduce((v,s)=>v+s.duration,0);sceneIndex=0;
      visible(true);ruler.replaceChildren(...scenes.map((s,i)=>{
        const b=btn('',()=>seek(i,true),'分镜 '+(i+1)+' '+s.name);b.append(el('i'));return b;
      }));
      const box=field.getBoundingClientRect();view={x:box.width/2,y:box.height/2,k:1};
      size();
      finish();
    }else if(old.selected!==next.selected){
      const target=[...nodes.values()].find(n=>n.type==='chunk'&&n.chunkId===next.selected);
      if(target && manual!==target.id){
        playing=false;manual=target.id;setInspect(target);
      }
      paintScene();request();
    }
    if(!rebuild&&Boolean(old.paused)!==Boolean(next.paused))pause(next.paused);
  }
  map.addEventListener('pointerdown',e=>{
    if(!data||e.target.closest('.at-node')||e.button!==0)return;
    playing=false;paintScene();
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,view:{...view}};
    map.classList.add('dragging');map.setPointerCapture(e.pointerId);
  });
  map.addEventListener('pointermove',e=>{
    if(!drag||e.pointerId!==drag.id)return;
    view={...drag.view,x:clamp(drag.view.x-(e.clientX-drag.x)/view.k,0,dimensions.w),
      y:clamp(drag.view.y-(e.clientY-drag.y)/view.k,0,dimensions.h)};
    dest={...view};renderCamera();
  });
  function endDrag(){drag=null;map.classList.remove('dragging');}
  map.addEventListener('pointerup',endDrag);map.addEventListener('pointercancel',endDrag);
  new ResizeObserver(size).observe(field);
  document.addEventListener('visibilitychange',()=>{lastFrame=0;if(!document.hidden&&data)request();});
  reduced.addEventListener('change',e=>{if(e.matches)finish();});
  // Keep surviving SVG nodes in place between server snapshots. An entering
  // node pulses once, when its evidence first arrives on this request.
  const live=document.getElementById('live-field'), liveMap=document.getElementById('live-map');
  const liveHeaders=svg('g',{'aria-hidden':'true'}),liveEdges=svg('g'), liveNodes=svg('g');
  liveMap.append(liveHeaders,liveEdges,liveNodes);
  const slots=new Map(), glyphs=new Map(), strands=new Map(), kinds=['entity','event','chunk'];
  const columnTitles=['线索实体','关联情景','原文段落'];
  const rows=[3,1,5,0,6,2,4];
  let snapshot=null;
  function drawLive(){
    if(!snapshot||live.hidden)return;
    const width=Math.max(280,field.clientWidth),height=Math.max(210,field.clientHeight-44);
    liveMap.setAttribute('viewBox',`0 0 ${width} ${height}`);
    const nodes=(snapshot.nodes||[]).filter(n=>kinds.includes(n.type));
    liveHeaders.replaceChildren();
    kinds.forEach((type,col)=>{
      const count=nodes.filter(n=>n.type===type).length;
      const header=svg('text',{x:width*(.14+.355*col),y:14,'text-anchor':'middle',class:'live-key'});
      header.textContent=columnTitles[col]+' · '+Math.min(count,rows.length);
      liveHeaders.append(header);
    });
    const keep=new Set(nodes.map(n=>n.id));
    for(const [id,g] of glyphs)if(!keep.has(id)){g.remove();glyphs.delete(id);slots.delete(id);}
    const coords=new Map();
    for(const n of nodes){
      const col=kinds.indexOf(n.type);
      if(!slots.has(n.id)){
        const used=new Set([...slots.values()].filter(v=>v.col===col).map(v=>v.row));
        const row=rows.find(r=>!used.has(r));
        if(row===undefined)continue;
        slots.set(n.id,{col,row});
      }
      const {row}=slots.get(n.id),x=width*(.14+.355*col),y=42+row*(height-73)/6;
      coords.set(n.id,{x,y});
      let g=glyphs.get(n.id);
      if(!g){
        g=svg('g',{class:'at-live-node','data-type':n.type,'data-id':n.id});
        g.append(svg('circle',{class:'live-aura',r:12}));
        g.append(n.type==='chunk'?svg('rect',{x:-5,y:-3.5,width:10,height:7,rx:1}):
          n.type==='event'?svg('path',{d:'M0,-5 L5,0 0,5 -5,0 Z'}):svg('circle',{r:4.5}));
        const label=svg('text',{y:17,'text-anchor':'middle'}),hint=svg('title');
        label.textContent=short(n.label||n.id,width<500?6:12);hint.textContent=kind[n.type]+' · '+(n.label||n.id);
        g.append(label,hint);glyphs.set(n.id,g);liveNodes.append(g);
      }
      g.setAttribute('transform',`translate(${x} ${y})`);
    }
    const shown=new Set();
    for(const e of snapshot.edges||[]){
      const p=coords.get(e.source),q=coords.get(e.target);
      if(!p||!q)continue;
      const d=`M${p.x},${p.y} Q${(p.x+q.x)/2+(p.x===q.x?32:0)},${(p.y+q.y)/2-12} ${q.x},${q.y}`;
      const key=JSON.stringify([e.type,e.source,e.target]);shown.add(key);
      let path=strands.get(key);
      if(!path){
        path=svg('path',{class:'at-edge live-strand','data-type':e.type,pathLength:1});
        strands.set(key,path);liveEdges.append(path);
      }
      path.setAttribute('d',d);
    }
    for(const [key,path] of strands)if(!shown.has(key)){path.remove();strands.delete(key);}
    document.getElementById('live-empty').hidden=coords.size>0;
  }
  function liveFrame(event){
    if(event)hideFeedback();
    if(!event){
      delete field.dataset.liveStage;live.hidden=true;snapshot=null;
      liveNodes.replaceChildren();liveEdges.replaceChildren();liveHeaders.replaceChildren();
      slots.clear();glyphs.clear();strands.clear();return;
    }
    field.dataset.liveStage=event.stage;live.hidden=false;
    document.getElementById('live-empty').hidden=!!snapshot?.nodes?.length;
    if(event.graph){snapshot=event.graph;drawLive();}
  }
  new ResizeObserver(drawLive).observe(field);
  const feedback=el('section','at-feedback');feedback.id='feedback-scene';feedback.hidden=true;
  feedback.setAttribute('aria-label','反馈连接的权重变化');
  const fHeader=el('div','feedback-head'),fHeading=el('div'),fTitle=el('h3'),fType=el('small');
  const fClose=btn('返回图谱',()=>hideFeedback(true));fClose.dataset.action='close';
  fHeading.append(fType,fTitle);fHeader.append(fHeading,fClose);
  const figure=el('div','feedback-figure'),fSvg=svg('svg',{'aria-hidden':'true'});
  const fEdge=svg('path',{class:'feedback-edge',fill:'none'});
  const fArrow=svg('path',{class:'feedback-arrow',d:'M-8 -4L0 0L-8 4',fill:'none'});
  const pixels=[0,1].map(()=>svg('circle',{r:3.5,class:'feedback-energy'}));
  fSvg.append(fEdge,fArrow,...pixels);
  function endpoint(cls){
    const node=el('div','feedback-point '+cls),dot=el('i','feedback-dot'),label=el('small'),name=el('b');
    node.append(dot,label,name);return {node,dot,label,name};
  }
  const source=endpoint('feedback-source'),target=endpoint('feedback-target');
  const fMeter=el('div','feedback-meter'),fAmount=el('strong'),fWeight=el('div','feedback-weights');
  fMeter.append(el('small',null,'连接权重'),fAmount);
  figure.append(fSvg,source.node,target.node,fMeter);
  const fFoot=el('div','feedback-foot'),fAgain=btn('再看一次',()=>{if(feedbackState)startFeedback(feedbackState.change);});
  fAgain.dataset.action='replay';fFoot.append(fWeight,fAgain);
  feedback.append(fHeader,figure,fFoot);field.append(feedback);
  let feedbackState=null,feedbackFrame=0;
  const sourceName=id=>'第'+chapter(id)+'回 · 第'+(Number(String(id).split('_').at(-1))+1)+'段';
  function hideFeedback(restore=false){
    cancelAnimationFrame(feedbackFrame);feedbackFrame=0;feedbackState=null;
    const anchored=field.classList.contains('feedback-on-graph');
    feedback.hidden=true;field.classList.remove('feedback-open','feedback-on-graph');
    map.removeAttribute('inert');
    for(const el of map.querySelectorAll('.feedback-witness,.feedback-touched'))el.classList.remove('feedback-witness','feedback-touched');
    if(anchored&&data){view=dest={x:dimensions.w/2,y:dimensions.h/2,k:1};renderCamera();}
    if(restore){const motion=document.getElementById('motion');motion?.focus({preventScroll:true});}
  }
  function anchoredCurve(change,w,h){
    const link=change.kind==='link',src='c:'+change.source,dst='c:'+change.target;
    const a=points.get(src),b=points.get(dst);
    if(!data||!b||(link&&!a))return null;
    // Place the camera around the existing atlas coordinates. Move the whole
    // network together so the relationship still sits among its actual neighbors.
    const k=link?Math.min(3.5,w*.56/Math.max(1,Math.abs(a.x-b.x)),h*.29/Math.max(1,Math.abs(a.y-b.y))):1.2;
    const center=link?{x:(a.x+b.x)/2,y:(a.y+b.y)/2}:b;
    view=dest={x:center.x-(link?0:w*.22/k),y:center.y-h*.025/k,k};
    renderCamera();
    const project=p=>({x:(p.x-view.x)*k+w/2,y:(p.y-view.y)*k+h/2});
    const p=link?project(a):{x:w*.24,y:h*.52},q=project(b);
    const activeEdge=edgeElements.find(item=>item.e.type==='reader'&&item.e.source===src&&item.e.target===dst);
    if(activeEdge)activeEdge.path.classList.add('feedback-touched');
    nodeElements.get(dst)?.group.classList.add('feedback-witness');
    if(link)nodeElements.get(src)?.group.classList.add('feedback-witness');
    const c=activeEdge?project(activeEdge.c):{x:(p.x+q.x)/2,y:(p.y+q.y)/2-Math.min(55,h*.16)};
    return {p,q,c};
  }
  function paintFeedback(){
    if(!feedbackState)return;
    const {change,age}=feedbackState,t=clamp(age/2700,0,1),ease=t*t*(3-2*t);
    const value=change.beforeWeight+(change.afterWeight-change.beforeWeight)*ease;
    const w=figure.clientWidth,h=figure.clientHeight;
    if(!w||!h)return;
    const anchored=feedback.dataset.mode==='graph'&&anchoredCurve(change,w,h);
    const {p,q,c}=anchored||{p:{x:w*.18,y:h*.49},q:{x:w*.82,y:h*.49},c:{x:w*.5,y:h*.49-Math.min(47,h*.26)}};
    source.node.style.left=p.x+'px';source.node.style.top=p.y+'px';
    target.node.style.left=q.x+'px';target.node.style.top=q.y+'px';
    const vertical=anchored&&Math.abs(p.x-q.x)<w*.28;
    source.node.classList.toggle('label-above',vertical&&p.y<q.y);
    target.node.classList.toggle('label-above',vertical&&q.y<=p.y);
    if(anchored){
      // Keep the weight readout away from either directly labelled endpoint.
      fMeter.style.left=vertical?clamp((p.x+q.x)*.5+w*.21,w*.21,w*.78)+'px':(p.x+q.x)*.5+'px';
      fMeter.style.top=clamp((p.y+q.y)*.5-(vertical?0:33),h*.30,h*.70)+'px';
    }else{fMeter.style.removeProperty('left');fMeter.style.removeProperty('top');}
    const length=Math.hypot(q.x-c.x,q.y-c.y)||1;
    const endX=q.x-10*(q.x-c.x)/length,endY=q.y-10*(q.y-c.y)/length;
    fSvg.setAttribute('viewBox',`0 0 ${w} ${h}`);
    // The arc starts and ends at the two visible nodes. Only an existing
    // nonzero connection gets ink; a zero-weight connection has no arrow.
    fEdge.setAttribute('d',`M ${p.x} ${p.y} Q ${c.x} ${c.y} ${endX} ${endY}`);
    const magnitude=Math.abs(value),exists=magnitude>.00001;
    feedback.dataset.polarity=exists?(value<0?'negative':'positive'):'neutral';
    fEdge.style.display=exists?'':'none';fArrow.style.display=exists?'':'none';
    fEdge.dataset.weight=value.toFixed(3);
    fEdge.style.strokeWidth=(.7+magnitude*2.1)+'px';
    fEdge.style.opacity=Math.min(1,magnitude*2);
    fArrow.style.opacity=fEdge.style.opacity;
    fArrow.setAttribute('d',value<0?'M0 -6 L0 6':'M-8 -4L0 0L-8 4');
    fArrow.setAttribute('transform',`translate(${endX} ${endY}) rotate(${Math.atan2(q.y-c.y,q.x-c.x)*180/Math.PI})`);
    fAmount.textContent=magnitude<.005?'0.00':value.toFixed(2);
    target.dot.style.setProperty('--pulse',String(t===1?0:Math.sin(t*Math.PI)**2*(1+Math.cos(t*Math.PI*6))*.5));
    pixels.forEach((dot,i)=>{
      const progress=(age-i*560-160)/1100,shown=t<1&&progress>0&&progress<1&&exists;
      dot.style.display=shown?'':'none';if(!shown)return;
      const fading=(change.afterWeight-change.beforeWeight)*value<0;
      const v=fading?1-progress:progress,u=1-v;
      dot.setAttribute('cx',u*u*p.x+2*v*u*c.x+v*v*endX);
      dot.setAttribute('cy',u*u*p.y+2*v*u*c.y+v*v*endY);
    });
    feedback.dataset.phase=t===1?'settled':state.paused?'paused':'running';
  }
  function feedbackTick(now){
    feedbackFrame=0;if(!feedbackState)return;
    if(state.paused||document.hidden||reduced.matches){syncFeedbackMotion();return;}
    const f=feedbackState;
    if(f.last)f.age=Math.min(2700,f.age+now-f.last);
    f.last=now;paintFeedback();
    if(f.age<2700)feedbackFrame=requestAnimationFrame(feedbackTick);
  }
  function syncFeedbackMotion(){
    if(!feedbackState)return;
    cancelAnimationFrame(feedbackFrame);feedbackFrame=0;feedbackState.last=0;
    if(reduced.matches)feedbackState.age=2700;
    fAgain.hidden=feedbackState.change.afterWeight===feedbackState.change.beforeWeight||state.paused||reduced.matches;
    paintFeedback();
    if(!state.paused&&!reduced.matches&&!document.hidden&&feedbackState.age<2700)
      feedbackFrame=requestAnimationFrame(feedbackTick);
  }
  function startFeedback(change){
    const same=change.beforeWeight===change.afterWeight;
    feedbackState={change,age:same||reduced.matches||state.paused?2700:0,last:0};
    syncFeedbackMotion();
  }
  function showFeedback(change){
    if(!change||!['passage','reject','link'].includes(change.kind)||!Number.isFinite(change.beforeWeight)||!Number.isFinite(change.afterWeight))return;
    const link=change.kind==='link',before=change.beforeWeight,after=change.afterWeight;
    const direction=after>before?'increase':after<before?'decrease':'steady';
    hideFeedback();
    playing=false;manual=null;setInspect(null);
    if(data)finish();
    const anchored=data&&points.has('c:'+change.target)&&(!link||points.has('c:'+change.source));
    Object.assign(feedback.dataset,{kind:change.kind,direction,before:String(before),after:String(after),mode:anchored?'graph':'detail'});
    feedback.hidden=false;field.classList.add('feedback-open');
    map.setAttribute('inert','');
    field.classList.toggle('feedback-on-graph',!!anchored);
    if(link)fTitle.textContent=direction==='steady'?'权重保持不变':direction==='increase'?'这条连接增强了':after===0?'这条连接已撤销':'这条连接减弱了';
    else if(after===before)fTitle.textContent='段落偏好保持不变';
    else if(after===0)fTitle.textContent='段落偏好归零';
    else if(after<0)fTitle.textContent=after<before?'这段原文受到抑制':'对这段原文的抑制减弱了';
    else fTitle.textContent=after>before?'这段原文获得优先推荐':'对这段原文的偏好减弱了';
    fType.textContent=link?'原文之间的联想':'提问与原文的联想'+(change.decisionAfter==='reject'?' · 本题标记没用':change.decisionAfter==='passage'?' · 本题标记有用':'');
    fMeter.firstChild.textContent=link?'连接权重':'净偏好权重';
    fWeight.textContent=(link?'权重变化　':'净权重变化　')+before.toFixed(2)+' → '+after.toFixed(2);
    fAgain.hidden=direction==='steady'||state.paused||reduced.matches;
    source.node.dataset.id=link?change.source:'question';target.node.dataset.id=change.target;
    Object.assign(fEdge.dataset,{source:source.node.dataset.id,target:change.target});
    source.label.textContent=link?'起点原文':'读者的提问';
    source.name.textContent=link?sourceName(change.source):change.query||'标记时的提问';
    source.name.title=source.name.textContent;
    target.label.textContent=link?'关联原文':'反馈原文';
    target.name.textContent=sourceName(change.target);
    startFeedback(change);
    fClose.focus({preventScroll:true});
    const bounds=figure.getBoundingClientRect();
    const focusY=(bounds.top+bounds.bottom)/2;
    if(focusY>innerHeight-64||focusY<80)feedback.scrollIntoView({block:'center',behavior:state.paused||reduced.matches?'instant':'smooth'});
  }
  new ResizeObserver(paintFeedback).observe(figure);
  document.addEventListener('visibilitychange',syncFeedbackMotion);
  reduced.addEventListener('change',syncFeedbackMotion);
  window.readerAtlas={update,replay,pause,finish,liveFrame,showFeedback};
})();
