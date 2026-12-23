'use strict';
const $ = selector => document.querySelector(selector);
const DATA = JSON.parse($('#model-data').textContent);
const {vit, weight_index: weights} = DATA;
const graphs = Object.fromEntries(DATA.graphs.map(g => [g.id, g]));
const sources = Object.fromEntries(DATA.evidence.map(e => [e.id, e]));
let layer = 0, current, selected;

// Only assign positions here. All labels, shapes, connections and drill targets come from the audit IR.
const layout = {
  overview: ['pixels embeddings encoder norm cls classifier logits'],
  root: ['pixels embeddings encoder norm', '. logits classifier cls'],
  embeddings: ['input conv flatten transpose', 'output dropout position_add concat', '. . position_embedding cls_token'],
  block: ['input ln1 attention residual_1', 'output residual_2 mlp ln2'],
  attention: ['. q_proj q_reshape q_transpose . score scale',
              'input k_proj k_reshape k_transpose k_t . softmax',
              '. v_proj v_reshape v_transpose . context attn_dropout',
              '. output dropout dense merge transpose .'],
  mlp: ['input fc1 gelu', 'output dropout fc2']
};
function svg(tag, attrs, label) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  Object.entries(attrs).forEach(([name,value]) => el.setAttribute(name,value));
  if (label !== undefined) el.textContent = label;
  return el;
}
function add(parent, tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  parent.append(el);
  return el;
}
function draw(container, graph, view) {
  const small = view === 'overview', dense = view === 'attention';
  const rows = layout[view].map(row => row.split(' '));
  const w = dense ? 164 : 178, h = small ? 74 : 68;
  const dx = w + (small ? 34 : 48), dy = h + (dense ? 38 : 60);
  const top = view === 'block' ? 58 : small ? 16 : 14;
  const width = dx * rows[0].length, height = 2*top + dy*(rows.length-1) + h;
  const pos = {};
  rows.forEach((row,j) => row.forEach((id,i) => {
    if (id !== '.') pos[id] = {x:dx*(i+.5), y:top+dy*j+h/2};
  }));
  const root = svg('svg', {viewBox:[0,0,width,height].join(' '), 'aria-label':graph.title, role:'group', 'data-graph-id':graph.id});
  container.dataset.view = view;
  container.replaceChildren(root);
  const defs = svg('defs', {});
  for (const [kind, color] of [['activation','#4165c1'],['residual','#6743bc']]) {
    const arrow = svg('marker', {id:view+'-'+kind,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:5,markerHeight:5,orient:'auto'});
    arrow.append(svg('path', {d:'M0 0 L10 5 L0 10Z',fill:color}));
    defs.append(arrow);
  }
  root.append(defs);
  for (const edge of graph.edges) {
    const {source, target, kind} = edge;
    const a = pos[source], b = pos[target], sx = Math.sign(b.x-a.x), sy = Math.sign(b.y-a.y);
    let d;
    if (kind === 'residual') {
      const side = sy ? 1 : -1, lane = sy ? height-15 : 15;
      const start = sy ? 'M'+(a.x+w/2)+' '+a.y+' H'+(width-7) : 'M'+a.x+' '+(a.y-h/2);
      d = start+' V'+lane+' H'+b.x+' V'+(b.y+side*(h/2+4));
    } else if (sx === 0) {
      d = 'M'+a.x+' '+(a.y+sy*h/2)+' V'+(b.y-sy*(h/2+4));
    } else if (sy === 0) {
      d = 'M'+(a.x+sx*w/2)+' '+a.y+' H'+(b.x-sx*(w/2+4));
    } else if (source === 'input') {
      d = 'M'+a.x+' '+(a.y+sy*h/2)+' V'+b.y+' H'+(b.x-w/2-4);
    } else {
      d = 'M'+(a.x+w/2)+' '+a.y+' H'+b.x+' V'+(b.y-sy*(h/2+4));
    }
    const path = svg('path', {d,class:'agent-edge '+kind,'data-source':source,'data-target':target,
                             'marker-end':'url(#'+view+'-'+kind+')'});
    path.append(svg('title',{},source+' → '+target+' · '+edge.evidence.join(', ')));
    root.append(path);
  }
  for (const n of graph.nodes) {
    const {x,y} = pos[n.id];
    const kind = n.drill ? 'module' : n.id.startsWith('residual') ? 'add' :
      ['input','output','pixels','logits'].includes(n.id) ? 'boundary' : 'op';
    const group = svg('g',{class:'agent-node '+kind,'data-node-id':n.id,role:'button',tabindex:0,
                       'aria-label':n.op+' '+n.shape+(n.drill?' 展开':'')});
    root.append(group);
    group.append(svg('rect',{x:x-w/2,y:y-h/2,width:w,height:h,rx:10}),
                 svg('title',{},n.op+' · '+n.shape+' · '+n.formula));
    for (const [label,offset,cls] of [[n.op+(n.drill?' ↗':''),-5,'label'],[n.shape,17,'tensor']]) {
      const text = svg('text',{x,y:y+offset,class:cls},label);
      group.append(text);
      if (text.getComputedTextLength() > w-20) {
        text.setAttribute('textLength',w-20);
        text.setAttribute('lengthAdjust','spacingAndGlyphs');
      }
    }
    function activate(keyboard) {
      if (n.drill) openGraph(targetGraph(n),null,keyboard);
      else if (small) openGraph('root',n.id,keyboard);
      else inspect(n);
    }
    group.onclick = () => activate(false);
    group.onkeydown = e => {
      if (e.key==='Enter' || e.key===' ') { e.preventDefault(); activate(true); }
    };
  }
}
function targetGraph(node) {
  return node.id === 'encoder' ? 'block_'+layer : node.drill;
}
function highlight(container, id) {
  container.querySelectorAll('.agent-node').forEach(el => {
    const on = el.dataset.nodeId === id;
    el.classList.toggle('selected',on);
    el.setAttribute('aria-pressed',on);
  });
}
function inspect(node) {
  selected = node;
  highlight($('#graphCanvas'),node.id);
  if (current.id === 'root') highlight($('#overview'),node.id);
  $('#nodePath').textContent = current.id+' / '+node.id;
  $('#formulaTitle').textContent = node.op;
  $('#formulaText').textContent = node.formula;
  $('#formulaShape').textContent = node.shape;
  $('#expand').hidden = !node.drill;
  $('#expand').onclick = () => openGraph(targetGraph(node), null, true);
  const params = $('#parameters');
  params.replaceChildren();
  if (node.parameters.length) add(params,'h3',weights.tensors ? '权重张量' : '推导的参数名 · 头部未核验');
  for (const name of node.parameters) {
    add(params,'code',name);
    const entry = weights.tensors?.[name];
    if (entry) add(params,'span',entry.dtype+'  ['+entry.shape+'] · '+entry.shape.reduce((a,b)=>a*b,1).toLocaleString('en-US')+' 个参数');
  }
  const links = $('#connections'), refs = new Set(node.evidence);
  links.replaceChildren();
  add(links,'h3','相邻连接');
  for (const e of current.edges.filter(e => e.target===node.id || e.source===node.id)) {
    add(links,'p',e.source+' → '+e.target+(e.kind==='residual'?' · 残差':'')+'　'+e.evidence.join(' '));
    e.evidence.forEach(id => refs.add(id));
  }
  const list = $('#formulaEvidence');
  list.replaceChildren();
  for (const id of refs) {
    const e = sources[id], details = add(list,'details','');
    const rule = e.kind==='framework_reference';
    add(details,'summary',id+' · '+(rule?'参考实现':e.source)+' '+e.locator);
    add(details,'p',e.excerpt);
    if (rule && e.source.startsWith('https://github.com/')) {
      const link = add(details,'a','查看固定版本源码 ↗');
      link.href=e.source; link.rel='noopener noreferrer'; link.target='_blank';
    }
  }
  $('#formulaDrawer').scrollTop=0;
}
function openGraph(id, selectId, focus=false) {
  const [view, index] = id.split('_');
  if (index !== undefined) layer = Number(index);
  current = graphs[id];
  $('#back').disabled = !current.parent;
  $('#layer').value = String(layer);
  document.querySelectorAll('[data-layer]').forEach(b => b.setAttribute('aria-pressed',Number(b.dataset.layer)===layer));
  document.querySelectorAll('button[data-view]').forEach(b => b.setAttribute('aria-pressed',b.dataset.view===view));
  $('#graphTitle').textContent = current.title;
  $('#graphPath').textContent = current.description;
  highlight($('#overview'),view==='embeddings'?'embeddings':'encoder');
  const canvas = $('#graphCanvas');
  draw(canvas, current, view);
  const defaults = {root:'encoder',embeddings:'conv',block:'attention',attention:'score',mlp:'fc1'};
  const chosen = current.nodes.find(n=>n.id===(selectId || defaults[view]));
  inspect(chosen);
  const active = canvas.querySelector('.selected');
  if (focus) active.focus({preventScroll:true});
  const bbox = active.getBoundingClientRect(), bounds = canvas.getBoundingClientRect();
  if (bbox.right>bounds.right || bbox.left<bounds.left) canvas.scrollLeft += bbox.left-bounds.left-(bounds.width-bbox.width)/2;
}
function back() {
  if (!current.parent) return;
  const parent = graphs[current.parent];
  openGraph(parent.id, parent.nodes.find(n=>targetGraph(n)===current.id).id, true);
}
function chooseLayer(i) {
  layer = i;
  const view = current.id.split('_')[0];
  const within = ['attention','mlp','block'].includes(view);
  openGraph((within ? view : 'block')+'_'+layer, within ? selected.id : null);
}
$('#back').onclick = back;
document.addEventListener('keydown', e => { if (e.key==='Escape' && e.target.tagName!=='SELECT') back(); });
for (let i=0; i<vit.layers; ++i) {
  const b = add($('#layers'),'button',String(i));
  b.dataset.layer = i;
  b.setAttribute('aria-label','第 '+i+' 层');
  b.onclick=()=>chooseLayer(i);
  $('#layer').add(new Option('第 '+i+' 层',String(i)));
}
if (vit.layers>12) { $('#layers').hidden=true; $('#layers').style.display='none'; $('#layer').style.display='block'; }
$('#layer').onchange = e => chooseLayer(Number(e.target.value));
for (const b of document.querySelectorAll('button[data-view]')) {
  b.onclick = () => openGraph(graphs[b.dataset.view] ? b.dataset.view : b.dataset.view+'_'+layer);
}
const commit = DATA.commit || DATA.revision;
$('#commit').textContent = 'HF · '+commit.slice(0,12)+' ↗';
$('#commit').title = commit;
$('#commit').href = 'https://huggingface.co/'+DATA.repo_id+'/tree/'+encodeURIComponent(commit);
$('#coverage').textContent = weights.tensors ? weights.tensor_count+' 个张量已核对 · '+weights.total_parameters.toLocaleString('en-US')+' 参数' : '配置推导 · 未核对权重头';
$('#coverage').classList.toggle('partial',!weights.tensors);
$('#dimensions').textContent = [vit.image_size.join(' × ')+' 输入',vit.num_patches+' 图块 + CLS',vit.layers+' 层',vit.heads+' 头',vit.num_labels+' 类'].join('　·　');
for (const item of ['ViTForImageClassification · '+commit, ...DATA.assumptions, ...DATA.unresolved]) add($('#scope'),'p',item);
if (weights.header_sha256) add($('#scope'),'p','safetensors 头部 SHA-256　'+weights.header_sha256);
draw($('#overview'),graphs.root,'overview');
openGraph('block_0');
