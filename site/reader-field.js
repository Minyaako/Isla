(() => {
  'use strict';
  const canvas = document.getElementById('terrain');
  const layer = document.getElementById('overview-layer');
  const nav = document.getElementById('overview-nav');
  const caption = document.getElementById('overview-caption');
  const ctx = canvas.getContext('2d');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const TAU = Math.PI * 2;
  let view = {book:'sanguo',busy:false,paused:false,hasResults:false};
  let library, graph, byId, neighbors, selected = null, items = [], request = 0;
  let width = 1, height = 1, last = 0, clock = 0, transition = 0;
  let bookLoaded = '';
  const labels = new Map();
  const positions = new Map();
  const stars = Array.from({length:180}, (_, i) => ({
    x: ((137.51*i + i*i*.623) % 997)/997,
    y: ((71.27*i + i*i*1.271) % 991)/991, r: i%9===0 ? 1 : .52
  }));
  function queue(){
    if(ctx && !request && !view.hasResults && !document.hidden) request=requestAnimationFrame(paint);
  }
  function switchBook() {
    bookLoaded=view.book;selected=null;positions.clear();labels.clear();layer.replaceChildren();
    graph=library?.[view.book];nav.hidden=true;
    if(!graph){items=[];queue();return;}
    byId=new Map(graph.nodes.map(n=>[n.id,n]));
    neighbors=new Map(graph.nodes.map(n=>[n.id,new Set()]));
    for(const e of graph.edges){
      neighbors.get(e.source)?.add(e.target);
      neighbors.get(e.target)?.add(e.source);
    }
    arrange();
  }
  function arrange() {
    if(!graph)return;
    const people=graph.nodes.filter(n=>n.type==='entity');
    const mobile=width<500;
    const anchors=mobile ? [[.28,.26],[.73,.27],[.49,.53],[.22,.73],[.78,.74]] :
      [[.23,.37],[.52,.22],[.77,.37],[.66,.74],[.32,.74]];
    const map=new Map();
    const roots=selected?[byId.get(selected)]:people;
    roots.forEach((root,i)=>{
      const p=selected?[.5,.49]:(anchors[i]||[.5,.49]);
      map.set(root.id,p);
      const events=[...neighbors.get(root.id)].filter(id=>byId.get(id)?.type==='event');
      events.forEach((id,j)=>{
        const angle=TAU*j/Math.max(1,events.length)+i*.77+(selected?-.55:.2);
        const rx=selected ? .285 : .086, ry=selected ? .265 : .13;
        const e=map.get(id)||[p[0]+rx*Math.cos(angle),p[1]+ry*Math.sin(angle)];
        map.set(id,e);
        const texts=[...neighbors.get(id)].filter(cid=>byId.get(cid)?.type==='chunk');
        texts.forEach((cid,k)=>{
          if(map.has(cid))return;
          const a=angle+.4+k*.6;
          map.set(cid,[e[0]+(selected ? .077 : .042)*Math.cos(a),e[1]+(selected ? .091 : .061)*Math.sin(a)]);
        });
      });
    });
    const prev=new Map(positions);
    positions.clear();items=[];
    for(const [id,p] of map){
      const node=byId.get(id),xy=prev.get(id)||{x:width*.5,y:height*.5};
      const item={node,x:xy.x,y:xy.y,sx:xy.x,sy:xy.y,tx:p[0]*width,ty:p[1]*height};
      items.push(item);positions.set(id,item);
    }
    transition=performance.now();buttons();queue();
  }
  function buttons(){
    layer.replaceChildren();labels.clear();
    if(view.hasResults || view.busy)return;
    nav.hidden=!selected;
    if(selected)caption.textContent=byId.get(selected).label+' · 事件与出处';
    document.getElementById('field-stat').textContent=items.filter(v=>v.node.type==='event').length+' 个情景';
    document.getElementById('field-label').textContent=selected?'选择情景，核读原文':'全书图谱选读 · 点人物展开';
    for(const {node} of items){
      if(node.type!=='entity' && (!selected || node.type!=='event'))continue;
      const b=document.createElement('button');b.type='button';
      b.className='overview-node '+node.type;
      b.textContent=node.type==='entity'?node.label:'第'+node.chapter+'回 · '+node.label;
      b.title=node.type==='entity'?'展开'+node.label+'的事件':node.excerpt||node.label;
      b.addEventListener('click',()=>{
        if(node.type==='entity'){
          selected=selected===node.id?null:node.id;arrange();
          if(selected)document.getElementById('overview-back').focus({preventScroll:true});
        } else {
          const chunk=node.chunkId||[...neighbors.get(node.id)].map(id=>byId.get(id)).find(n=>n?.type==='chunk')?.chunkId;
          if(chunk)view.onChunk?.(chunk);
        }
      });
      layer.appendChild(b);labels.set(node.id,b);
    }
  }
  function paint(now){
    request=0;if(view.hasResults||document.hidden)return;
    const moving=!view.paused&&!reduced.matches;
    const progress=moving?Math.min(1,Math.max(0,(now-transition)/1350)):1;
    if(moving && now-last<32){queue();return;}
    if(moving)clock+=Math.min(64,now-last);
    last=now;
    ctx.clearRect(0,0,width,height);
    ctx.fillStyle='#101d20';ctx.fillRect(0,0,width,height);
    for(const s of stars){
      ctx.fillStyle=s.r===1?'rgba(197,223,215,.43)':'rgba(189,216,211,.26)';
      ctx.fillRect(s.x*width,s.y*height,s.r,s.r);
    }
    const u=1-(1-progress)**3;
    for(const v of items){
      v.x=v.sx+(v.tx-v.sx)*u;v.y=v.sy+(v.ty-v.sy)*u;
      const b=labels.get(v.node.id);
      if(b){b.style.left=v.x+'px';b.style.top=v.y+'px';}
      if(v.node.type!=='entity')continue;
      const radius=selected?Math.min(width,height)*.46:Math.min(width,height)*.23;
      const gradient=ctx.createRadialGradient(v.x,v.y,1,v.x,v.y,radius);
      gradient.addColorStop(0,'rgba(109,171,155,.25)');gradient.addColorStop(.4,'rgba(69,123,119,.12)');
      gradient.addColorStop(1,'rgba(40,82,83,0)');ctx.fillStyle=gradient;
      ctx.fillRect(v.x-radius,v.y-radius,radius*2,radius*2);
    }
    let edgeIndex=0;
    for(const e of graph?.edges||[]){
      const a=positions.get(e.source),b=positions.get(e.target);
      if(!a||!b)continue;
      ctx.strokeStyle=e.type==='participant'?'rgba(152,207,186,.52)':'rgba(221,188,133,.43)';
      ctx.lineWidth=e.type==='participant'?1.1:.85;
      ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
      if(moving && view.busy){
        const t=(clock/2600+edgeIndex*.173)%1;
        ctx.fillStyle='rgba(238,216,166,.92)';ctx.beginPath();
        ctx.arc(a.x+(b.x-a.x)*t,a.y+(b.y-a.y)*t,1.8,0,TAU);ctx.fill();
      }
      edgeIndex++;
    }
    for(const v of items){
      const type=v.node.type;
      const r=type==='entity'?4.6:type==='event'?3:1.9;
      ctx.fillStyle=type==='chunk'?'#9acbd3':type==='entity'?'#c9ecc2':'#e5ba83';
      ctx.beginPath();
      if(type==='event'){
        ctx.moveTo(v.x,v.y-r);ctx.lineTo(v.x+r,v.y);ctx.lineTo(v.x,v.y+r);
        ctx.lineTo(v.x-r,v.y);ctx.closePath();
      }else if(type==='chunk'){
        ctx.rect(v.x-r,v.y-r*.7,r*2,r*1.4);
      }else{
        ctx.arc(v.x,v.y,r,0,TAU);
      }
      ctx.fill();
      if(type==='entity'){
        const radius=12+(moving?((clock/1900)%1)*13:0);
        ctx.strokeStyle='rgba(173,224,202,.25)';ctx.lineWidth=.85;
        ctx.beginPath();ctx.arc(v.x,v.y,radius,0,TAU);ctx.stroke();
      }
    }
    if(moving&&(items.length||progress<1))queue();
  }
  document.getElementById('overview-back').addEventListener('click',()=>{
    const root=selected;selected=null;arrange();labels.get(root)?.focus({preventScroll:true});
  });
  window.drawReaderField=state=>{
    const changed=view.book!==state.book||view.hasResults!==state.hasResults||view.busy!==state.busy;
    view={...view,...state};
    canvas.hidden=!!view.hasResults;layer.hidden=!!view.hasResults||view.busy;
    if(bookLoaded!==view.book)switchBook();
    if(changed){if(view.busy)selected=null;arrange();}
    nav.hidden=!selected||view.hasResults||view.busy;
    queue();
  };
  new ResizeObserver(()=>{
    if(view.hasResults)return;
    const box=canvas.getBoundingClientRect();if(!box.width||!box.height)return;
    width=box.width;height=box.height;const dpr=Math.min(2,devicePixelRatio||1);
    canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);ctx?.setTransform(dpr,0,0,dpr,0,0);
    arrange();queue();
  }).observe(document.getElementById('field'));
  document.addEventListener('visibilitychange',queue);reduced.addEventListener('change',queue);
  fetch('/reader-overview.json').then(r=>{
    if(!r.ok)throw Error('未能读取图谱索引');return r.json();
  }).then(data=>{library=data;switchBook();}).catch(()=>{
    if(!view.hasResults&&!view.busy)document.getElementById('field-label').textContent='全书图谱暂不可用 · 可直接检索';
  });
})();
