'use strict';
const $ = selector => document.querySelector(selector);
const DATA = JSON.parse($('#model-data').textContent);
const graphs = Object.fromEntries(DATA.graphs.map(g => [g.id, g]));
const sources = Object.fromEntries(DATA.evidence.map(e => [e.id, e]));
const titles = {root:'总览',clip_l:'CLIP-L',clip_g:'CLIP-G',t5:'T5-XXL',condition:'条件拼接',transformer:'MMDiT',block:'双流块',block_final:'末层',attention:'联合注意力',attention_final:'末层注意力',scheduler:'Euler',vae:'VAE'};
let current, layer=0;
// Layout only. Every operator, shape, connection and drill target comes from the audited graphs.
const layouts = {
  root:['. clip_l . noise . .','prompt clip_g condition transformer scheduler sample','. t5 timestep . image vae'],
  clip_l:['. . . sequence','ids embedding encoder pool'],
  clip_g:['. . . sequence','ids embedding encoder pool'],
  t5:['ids embed encoder','. output norm'],
  condition:['clip_l . . t5','clip_g concat_clip pad context','pooled_l pooled . .','pooled_g . . .'],
  transformer:['latent patch . time','context_in context blocks last','output unpatch proj norm'],
  block:['image ada_img . .','temb . joint .','context ada_ctx . .','image_res image_norm image_mlp image_out','context_res context_norm context_mlp context_out'],
  block_final:['image ada_img . .','temb . joint .','context ada_ctx . .','image_res image_norm image_mlp image_out'],
  attention:['image image_qkv image_norm .','context context_qkv context_norm concat','split merge sdpa .','image_out context_out . .'],
  scheduler:['velocity cfg .','latent euler next','schedule . .'],
  vae:['latent scale conv mid','up3 up2 up1 up0','out rgb . .'],
};
layouts.attention_final = layouts.attention;
function svg(tag, attrs, label) {
  const e = document.createElementNS('http://www.w3.org/2000/svg',tag);
  Object.entries(attrs).forEach(([key,value])=>e.setAttribute(key,value));
  if(label!==undefined) e.textContent=label;
  return e;
}
function add(parent,tag,label) {
  const e=document.createElement(tag); e.textContent=label; parent.append(e); return e;
}
function draw(container,g,small=false) {
  const w=208,h=76,dx=252,dy=120;
  const rows=(layouts[g.id]||[]).map(r=>r.split(' '));
  const placed=new Set(rows.flat());
  for(const n of g.nodes) if(!placed.has(n.id)) rows.push([n.id]);
  const width=dx*Math.max(...rows.map(r=>r.length)), height=dy*rows.length;
  const pos={};
  rows.forEach((row,j)=>row.forEach((id,i)=>pos[id]={x:dx*(i+.5),y:dy*(j+.5)}));
  const view=small?'overview':g.id;
  const root=svg('svg',{viewBox:[0,0,width,height].join(' '),'aria-label':g.title,role:'group','data-graph-id':g.id});
  container.dataset.view=view; container.replaceChildren(root);
  const defs=svg('defs',{});
  for(const [kind,color] of [['activation','#4165c1'],['residual','#6743bc']]) {
    const arrow=svg('marker',{id:view+'-'+kind,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:5,markerHeight:5,orient:'auto'});
    arrow.append(svg('path',{d:'M0 0 L10 5 L0 10Z',fill:color})); defs.append(arrow);
  }
  root.append(defs);
  for(const edge of g.edges) {
    const {source,target,kind}=edge, a=pos[source], b=pos[target];
    const sx=Math.sign(b.x-a.x),sy=Math.sign(b.y-a.y);
    const nearX=Math.abs(b.x-a.x)===dx, nearY=Math.abs(b.y-a.y)===dy;
    let d;
    if(!sy && nearX) d='M'+(a.x+sx*w/2)+' '+a.y+' H'+(b.x-sx*(w/2+3));
    else if(!sx && nearY) d='M'+a.x+' '+(a.y+sy*h/2)+' V'+(b.y-sy*(h/2+3));
    else if(nearX) d='M'+(a.x+sx*w/2)+' '+a.y+' H'+(a.x+sx*dx/2)+' V'+b.y+' H'+(b.x-sx*(w/2+3));
    else if(nearY) d='M'+a.x+' '+(a.y+sy*h/2)+' V'+(a.y+sy*dy/2)+' H'+b.x+' V'+(b.y-sy*(h/2+3));
    else if(!sy) d='M'+a.x+' '+(a.y+h/2)+' V'+(a.y+dy/2-5)+' H'+b.x+' V'+(b.y+h/2+3);
    else if(!sx) d='M'+(a.x-w/2)+' '+a.y+' H'+(a.x-dx/2+6)+' V'+b.y+' H'+(b.x-w/2-3);
    else d='M'+(a.x+sx*w/2)+' '+a.y+' H'+(a.x+sx*dx/2)+' V'+(b.y-sy*dy/2)+' H'+b.x+' V'+(b.y-sy*(h/2+3));
    const path=svg('path',{d,class:'agent-edge '+kind,'data-source':source,'data-target':target,'marker-end':'url(#'+view+'-'+(kind==='residual'?'residual':'activation')+')'});
    path.append(svg('title',{},source+' → '+target+' '+edge.label)); root.append(path);
  }
  for(const n of g.nodes) {
    const {x,y}=pos[n.id];
    const kind=n.drill?'module':n.kind==='input'?'boundary':n.kind;
    const group=svg('g',{class:'agent-node '+kind,'data-node':n.id,role:'button',tabindex:0,'aria-label':n.op+' '+n.shape+(n.drill?' 展开':'')});
    root.append(group);
    group.append(svg('rect',{x:x-w/2,y:y-h/2,width:w,height:h,rx:10}),svg('title',{},n.op+' · '+n.shape+' · '+n.formula));
    const lines=n.shape.split(' + ');
    const labels=[[n.op+(n.drill?' ↗':''),lines.length>1?-13:-5,'label'],...lines.map((v,i)=>[v,lines.length>1?7+i*17:17,'tensor'])];
    for(const [label,offset,cls] of labels) {
      const t=svg('text',{x,y:y+offset,class:cls},label); group.append(t);
      if(t.getComputedTextLength()>w-18){ t.setAttribute('textLength',w-18); t.setAttribute('lengthAdjust','spacingAndGlyphs'); }
    }
    function activate(keyboard) {
      if(n.drill) openGraph(n.drill,null,keyboard);
      else if(small) openGraph('root',n.id,keyboard);
      else inspect(n);
      if(small) $('#step3').scrollIntoView({block:'nearest'});
    }
    group.onclick=()=>activate(false);
    group.onkeydown=e=>{ if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(true);} };
  }
}
function inspect(n) {
  $('#graphCanvas').querySelectorAll('g[data-node]').forEach(el=>{
    const on = el.dataset.node===n.id;
    el.classList.toggle('selected',on); el.setAttribute('aria-pressed',on);
  });
  $('#nodePath').textContent=current.id+' / '+n.id;
  $('#formulaTitle').textContent=n.op; $('#formulaShape').textContent=n.shape;
  $('#formulaText').textContent=n.formula; $('#expand').hidden=!n.drill;
  $('#expand').onclick=()=>openGraph(n.drill,null,true);
  const links=$('#connections'), refs=new Set(n.evidence);
  links.replaceChildren(); add(links,'h3','相邻连接');
  for(const e of current.edges.filter(e=>e.target===n.id||e.source===n.id)) {
    add(links,'p',e.source+' → '+e.target+' '+e.label); e.evidence.forEach(id=>refs.add(id));
  }
  const list=$('#formulaEvidence'); list.replaceChildren();
  for(const id of refs) {
    const e=sources[id], details=add(list,'details','');
    const rule=e.kind==='framework_reference';
    add(details,'summary',id+' · '+(rule?'参考实现':e.source)+' '+e.locator);
    add(details,'p',e.excerpt);
    if(rule && e.source.startsWith('https://github.com/')) {
      const link=add(details,'a','查看固定版本源码 ↗');
      link.href=e.source;link.rel='noopener noreferrer';link.target='_blank';
    }
  }
  $('#formulaDrawer').scrollTop=0;
}
function openGraph(id,selectId,focus=false) {
  current=graphs[id];
  if(id.endsWith('_final')) layer=37;
  if(['block','attention'].includes(id)&&layer===37) layer=0;
  $('#layer').value=String(layer);
  $('#back').disabled=!current.parent;
  document.querySelectorAll('button[data-view]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===id));
  const indexed=['block','block_final','attention','attention_final'].includes(id);
  $('#graphTitle').textContent=current.title+(indexed?' · 层索引 '+layer:'');
  $('#graphPath').textContent=current.description;
  draw($('#graphCanvas'),current);
  const defaults={root:'transformer',transformer:'blocks',block:'joint',block_final:'joint',attention:'sdpa',attention_final:'sdpa',scheduler:'euler',condition:'context',vae:'scale'};
  inspect(current.nodes.find(n=>n.id===(selectId||defaults[id]))||current.nodes[0]);
  const active=$('#graphCanvas .selected');
  if(focus) active.focus({preventScroll:true});
  const bounds=$('#graphCanvas').getBoundingClientRect(),box=active.getBoundingClientRect();
  if(box.right>bounds.right||box.left<bounds.left) $('#graphCanvas').scrollLeft+=box.left-bounds.left-(bounds.width-box.width)/2;
}
function back() {
  if(!current.parent) return;
  const parent=graphs[current.parent];
  openGraph(parent.id,parent.nodes.find(n=>n.drill===current.id)?.id,true);
}
$('#back').onclick=back;
document.addEventListener('keydown',e=>{ if(e.key==='Escape'&&e.target.tagName!=='SELECT') back(); });
for(let i=0;i<38;i++) $('#layer').add(new Option('索引 '+i+(i===37?' · 末层':''),String(i)));
$('#layer').onchange=e=>{
  layer=Number(e.target.value);
  const view=current.id.startsWith('attention')?'attention':'block';
  openGraph(view+(layer===37?'_final':''));
};
for(const g of DATA.graphs) {
  const b=document.createElement('button'); b.dataset.view=g.id;
  b.textContent=titles[g.id]||g.title; b.onclick=()=>openGraph(g.id);
  $('#graphTabs').insertBefore(b,$('.layer-picker'));
}
const commit=DATA.commit||DATA.revision;
$('#commit').textContent='HF · '+commit.slice(0,12)+' ↗';$('#commit').title=commit;
$('#commit').href='https://huggingface.co/'+DATA.repo_id+'/tree/'+encodeURIComponent(commit);
$('#coverage').textContent=DATA.provenance.kind==='metadata_snapshot'?'静态拓扑 · 元数据快照':'静态拓扑 · 模型配置';
for(const line of [DATA.repo_id+' · '+commit,...DATA.warnings,...DATA.assumptions,...DATA.unresolved]) add($('#scope'),'p',line);
if(Object.keys(DATA.provenance).length) add($('#scope'),'pre',JSON.stringify(DATA.provenance,null,2));
draw($('#overview'),graphs.root,true);
openGraph('transformer');
