'use strict';
const $=s=>document.querySelector(s);
const DATA=JSON.parse($('#model-data').textContent);
const G=Object.fromEntries(DATA.graphs.map(g=>[g.id,g]));
const E=Object.fromEntries(DATA.evidence.map(e=>[e.id,e]));
let current='root', layer=0;
const labels={root:'总览',preprocessing:'外部预处理',encoder:'Audio Encoder',decoder_module:'Causal Decoder'};
function graphBy(base){ return G[base+'_'+layer]||G[base]; }
function rows(g){
  const r={root:[['audio_input','preprocessing','audio_encoder'],['decoder_input','decoder','logits']],preprocessing:[['waveform','stft','power','mel','log','features']],encoder:[['input','conv1','gelu1','conv2','gelu2','transpose','position','blocks','norm','output']],decoder_module:[['tokens','embed','position','blocks','norm','projection','output']],encoder_block:[['input','ln1','self_attn','residual1','ln_ffn','ffn','output']],decoder_block:[['input','ln1','self_attn','residual1','ln_cross','cross_attn','residual2','ln_ffn','ffn','output']],encoder_attention:[['input','q_proj','k_proj','v_proj'],['scores','softmax','context','merge','out_proj']],decoder_self_attention:[['input','q_proj','k_proj','v_proj','self_kv'],['mask','scores','softmax','context','merge','out_proj']],decoder_cross_attention:[['input','memory','q_proj','k_proj','v_proj','cross_kv'],['scores','softmax','context','merge','out_proj']],encoder_ffn:[['input','fc1','gelu','fc2','output']],decoder_ffn:[['input','fc1','gelu','fc2','output']]};
  const p=g.id.replace(/_[0-9]+$/,''); const known=new Set(g.nodes.map(n=>n.id)); const out=(r[p]||[]).map(x=>x.filter(n=>known.has(n))); for(const n of known)if(!out.flat().includes(n))out.push([n]); return out;
}
function svg(tag,a={},text){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(a).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n}
function routeEdge(a,b,nodes,pos,W,H,width,height){
  const pad=4, boxes=nodes.map(n=>{const p=pos[n.id];return {id:n.id,l:p.x-W/2-pad,r:p.x+W/2+pad,t:p.y-H/2-pad,b:p.y+H/2+pad}});
  const ports=p=>[{x:p.x-W/2-pad,y:p.y,side:'L',len:pad},{x:p.x+W/2+pad,y:p.y,side:'R',len:pad},{x:p.x,y:p.y-H/2-pad,side:'T',len:pad},{x:p.x,y:p.y+H/2+pad,side:'B',len:pad}];
  const starts=ports(a),ends=ports(b),xs=new Set([-48,width+48]),ys=new Set([-48,height+48]);
  for(const z of boxes){xs.add(z.l);xs.add(z.r);ys.add(z.t);ys.add(z.b)}for(const p of [...starts,...ends]){xs.add(p.x);ys.add(p.y)}
  const X=[...xs].sort((m,n)=>m-n),Y=[...ys].sort((m,n)=>m-n),key=(i,j)=>i*Y.length+j;
  const clearH=(x1,x2,y)=>!boxes.some(z=>y>z.t+.1&&y<z.b-.1&&Math.max(Math.min(x1,x2),z.l+.1)<Math.min(Math.max(x1,x2),z.r-.1));
  const clearV=(x,y1,y2)=>!boxes.some(z=>x>z.l+.1&&x<z.r-.1&&Math.max(Math.min(y1,y2),z.t+.1)<Math.min(Math.max(y1,y2),z.b-.1));
  const sids=starts.map(p=>[X.indexOf(p.x),Y.indexOf(p.y)]),eids=ends.map(p=>[X.indexOf(p.x),Y.indexOf(p.y)]),N=X.length*Y.length*3,dist=new Float64Array(N);dist.fill(Infinity);const prev=new Int32Array(N);prev.fill(-1);const done=new Uint8Array(N),heap=[];
  const push=(id,c)=>{let i=heap.length;heap.push([id,c]);while(i){const p=(i-1)>>1;if(heap[p][1]<=c)break;heap[i]=heap[p];i=p}heap[i]=[id,c]};
  const pop=()=>{const out=heap[0],last=heap.pop();if(heap.length){let i=0;while(i*2+1<heap.length){let c=i*2+1;if(c+1<heap.length&&heap[c+1][1]<heap[c][1])c++;if(heap[c][1]>=last[1])break;heap[i]=heap[c];i=c}heap[i]=last}return out};
  for(let q=0;q<starts.length;q++){const [i,j]=sids[q],id=key(i,j)*3+(starts[q].side==='L'||starts[q].side==='R'?1:2);dist[id]=starts[q].len;push(id,dist[id])}
  let finish=-1,finishCost=Infinity;
  while(heap.length){const [state,cost]=pop();if(cost!==dist[state]||done[state])continue;done[state]=1;if(cost>finishCost)break;const cell=Math.floor(state/3),dir=state%3,i=Math.floor(cell/Y.length),j=cell%Y.length;
    for(let q=0;q<ends.length;q++)if(i===eids[q][0]&&j===eids[q][1]){const total=cost+ends[q].len;if(total<finishCost){finish=state;finishCost=total}}
    const moves=[[i-1,j,1,i>0&&clearH(X[i],X[i-1],Y[j]),i>0?X[i]-X[i-1]:0],[i+1,j,1,i+1<X.length&&clearH(X[i],X[i+1],Y[j]),i+1<X.length?X[i+1]-X[i]:0],[i,j-1,2,j>0&&clearV(X[i],Y[j],Y[j-1]),j>0?Y[j]-Y[j-1]:0],[i,j+1,2,j+1<Y.length&&clearV(X[i],Y[j],Y[j+1]),j+1<Y.length?Y[j+1]-Y[j]:0]];
    for(const [ni,nj,nd,ok,len] of moves)if(ok){const next=key(ni,nj)*3+nd,nc=cost+len+(dir&&dir!==nd?36:0);if(nc<dist[next]){dist[next]=nc;prev[next]=state;push(next,nc)}}
  }
  if(finish<0)return 'M'+a.x+' '+a.y+'L'+b.x+' '+b.y;
  const points=[];for(let s=finish;s>=0;s=prev[s]){const cell=Math.floor(s/3);points.push({x:X[Math.floor(cell/Y.length)],y:Y[cell%Y.length]})}points.reverse();
  const si=starts.findIndex(p=>p.x===points[0].x&&p.y===points[0].y),ei=ends.findIndex(p=>p.x===points.at(-1).x&&p.y===points.at(-1).y),sp=starts[si],ep=ends[ei],sv={L:{x:a.x-W/2,y:a.y},R:{x:a.x+W/2,y:a.y},T:{x:a.x,y:a.y-H/2},B:{x:a.x,y:a.y+H/2}}[sp.side],ev={L:{x:b.x-W/2,y:b.y},R:{x:b.x+W/2,y:b.y},T:{x:b.x,y:b.y-H/2},B:{x:b.x,y:b.y+H/2}}[ep.side];
  points.unshift(sv);points.push(ev);const compact=[];for(const p of points){if(compact.length>1){const u=compact[compact.length-2],v=compact[compact.length-1];if((u.x===v.x&&v.x===p.x)||(u.y===v.y&&v.y===p.y))compact.pop()}compact.push(p)}return compact.map((p,i)=>(i?'L':'M')+p.x+' '+p.y).join('');
}
function inspect(n){document.querySelectorAll('[data-node]').forEach(x=>x.classList.toggle('selected',x.dataset.node===n.id));$('#nodePath').textContent=current+' / '+n.id;$('#nodeTitle').textContent=n.op;$('#nodeShape').textContent=n.shape;$('#nodeFormula').textContent=n.formula;const params=n.parameters||[];$('#nodeParams').textContent=params.length?params.join('\n'):'无直接存储参数（边界/中间张量/共享别名）';const box=$('#nodeEvidence');box.replaceChildren();for(const id of n.evidence||[]){const e=E[id];if(!e)continue;const d=document.createElement('details'),ss=document.createElement('summary'),pp=document.createElement('p');ss.textContent=id+' · '+e.source+' · '+e.locator;pp.textContent=e.excerpt;d.append(ss,pp);box.append(d)}}
function activate(n){if(n.drill)open(n.drill);else inspect(n)}
function draw(g,container){
  const rs=rows(g), W=166,H=70,DX=196,DY=112,width=Math.max(860,DX*Math.max(...rs.map(r=>r.length))),height=Math.max(190,DY*rs.length+30),pos={};rs.forEach((r,j)=>r.forEach((id,i)=>pos[id]={x:DX*(i+.5),y:DY*(j+.5)}));if(g.id==='decoder_module'&&pos.memory&&pos.blocks)pos.memory={x:pos.blocks.x,y:pos.blocks.y+DY};
  const root=svg('svg',{viewBox:'-48 -48 '+(width+96)+' '+(height+96),role:'group','aria-label':g.title,'data-graph-id':g.id}),defs=svg('defs');[['activation','#2455c5'],['residual','#6d48be'],['kv_cache','#bd2638'],['external','#bc6a13']].forEach(([k,c])=>{const m=svg('marker',{id:'whisper-'+k,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:6,markerHeight:6,orient:'auto'});m.append(svg('path',{d:'M0 0L10 5L0 10Z',fill:c}));defs.append(m)});root.append(defs);
  for(const e of g.edges){const a=pos[e.source],b=pos[e.target];if(!a||!b)continue;const d=routeEdge(a,b,g.nodes,pos,W,H,width,height);const marker=e.kind==='kv_cache'||e.kind==='external'||e.kind==='residual'?e.kind:'activation',path=svg('path',{d,class:'edge '+e.kind,'marker-end':'url(#whisper-'+marker+')','data-source':e.source,'data-target':e.target});path.append(svg('title',{},e.source+' → '+e.target+' '+(e.label||'')));root.append(path)}
  for(const n of g.nodes){const a=pos[n.id];if(!a)continue;const k=n.drill?'module':n.kind==='external'?'boundary':n.kind,q=svg('g',{class:'agent-node '+k,'data-node':n.id,tabindex:0,role:'button','aria-label':n.op+' '+n.shape});q.append(svg('rect',{x:a.x-W/2,y:a.y-H/2,width:W,height:H,rx:9}),svg('title',{},n.op+' · '+n.shape+' · '+n.formula));const label=svg('text',{x:a.x,y:a.y-10},n.op+(n.drill?' ↗':'')),shape=svg('text',{x:a.x,y:a.y+19,class:'shapeText'},n.shape);label.setAttribute('textLength',String(W-12));label.setAttribute('lengthAdjust','spacingAndGlyphs');shape.setAttribute('textLength',String(W-12));shape.setAttribute('lengthAdjust','spacingAndGlyphs');q.append(label,shape);q.onclick=()=>activate(n);q.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(n)}};root.append(q)}container.replaceChildren(root)}
function open(id){if(!G[id])return;current=id;const g=G[id];$('#back').disabled=!g.parent;$('#graphTitle').textContent=g.title;$('#graphDescription').textContent=g.description;draw(g,$('#graphCanvas'));const x=g.nodes.find(n=>n.drill)||g.nodes[0];if(x)inspect(x)}
function tabs(){const t=$('#tabs');t.replaceChildren();for(const id of ['root','preprocessing','encoder','decoder_module']){const b=document.createElement('button');b.dataset.view=id;b.textContent=labels[id];b.className=id===current?'active':'';b.onclick=()=>open(id);t.append(b)}$('#graphCount').textContent=DATA.graphs.length+' 个分层图'}
$('#layerSelect').onchange=e=>{layer=Number(e.target.value);const p=current.replace(/_[0-9]+$/,'');if(p.startsWith('encoder_')||p.startsWith('decoder_'))open(p+'_'+layer)};
$('#subgraphSelect').onchange=e=>open(e.target.value);$('#back').onclick=()=>open(G[current].parent||'root');document.addEventListener('keydown',e=>{if(e.key==='Escape'&&G[current]?.parent)open(G[current].parent)});
for(let i=0;i<32;i++)$('#layerSelect').append(new Option(String(i),String(i)));for(const id of ['encoder','decoder_module','preprocessing'])$('#subgraphSelect').append(new Option(labels[id]||id,id));
$('#commit').textContent='HF revision '+(DATA.commit||DATA.revision);$('#dims').textContent=DATA.config.d_model+' hidden · Encoder '+DATA.config.encoder_layers+'L · Decoder '+DATA.config.decoder_layers+'L · '+DATA.config.vocab_size+' vocab';$('#status').textContent='离线 · 置信度 '+DATA.confidence;
for(const x of [...(DATA.warnings||[]),...(DATA.assumptions||[]),...(DATA.unresolved||[])]){const p=document.createElement('p');p.textContent=x;$('#auditContent').append(p)}tabs();open('root');draw(G.root,$('#rootCanvas'));
