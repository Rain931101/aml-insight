import {exportReport} from '../case-report.js';
import {timeline} from '../lab/calculations.mjs';
// Model scores: never show a rounded 1 or 0, which reads as certainty.
function fmtScore(v,d=5){const s=v.toFixed(d);if(v<1&&s===(1).toFixed(d))return '> 0.'+'9'.repeat(d);if(v>0&&s===(0).toFixed(d))return '< 0.'+'0'.repeat(d-1)+'1';return s}

const $ = selector => document.querySelector(selector);
const format = value => value.toLocaleString('zh-TW');
const columns = {graphsage:[2,3], xgboost:[4,5], rule_based:[6,7]};
const modelName = {graphsage:'GraphSAGE', xgboost:'XGBoost', rule_based:'規則式'};
const mode = new URLSearchParams(location.search).get('mode');
const performanceOnly = !['errors', 'notes'].includes(mode);
if (performanceOnly) document.querySelector('h1 + p').textContent = '比較固定門檻下的模型表現、查核量與跨資料測試結果。';

function setupResearchVersions(){
 if(!performanceOnly){
   const nav=$('#research-versions');nav.hidden=mode!=='errors';
   if(mode==='errors'){
     const button=nav.querySelector('[data-research-version="extension"]');
     const link=document.createElement('a');
     const target=new URL('../overview/',location.href);
     for(const id of ['setting','model','seed']){const value=new URL(location.href).searchParams.get(id);if(value!==null)target.searchParams.set(id,value);}
     target.searchParams.set('research','extension');
     link.href=target.href;link.textContent=button.textContent;link.className='research-version-link';button.replaceWith(link);
     $('#research-version-help').hidden=false;
     $('#research-version-help').textContent='誤判案例使用 E1 定稿結果；「探索性補強」連結會開啟另一組研究的資料比較，不會改動目前案例。';
   }
   return;
 }
 const dashboard=$('#dashboard'),extra=document.createElement('section');extra.id='supplementary-research';extra.className='supplementary-research';
 for(const element of [$('#external-tests'),$('#temporal-results').closest('.panel'),$('#pattern-results').closest('.panel')])extra.append(element);
 dashboard.append(extra);
 $('#research-versions').hidden=false;$('#research-version-help').hidden=false;
 function select(version){
   const extension=version==='extension';extra.hidden=!extension;
   for(const element of [$('#evaluation-controls'),$('#stats'),$('.performance'),$('#plain-summary'),$('#model-details')])element.hidden=extension;
   $('#status').hidden=extension;
   $('#research-version-help').textContent=extension?'探索性補強：每個區塊使用各自標示的資料與模型設定，不能與 E1 混成同一次結果。':'E1 封存評估：下方指標、查核量與方法比較都使用上方相同設定。';
   document.querySelector('h1').textContent=extension?'探索性補強與資料比較':'模型抓得到多少？';
   document.querySelector('.eyebrow').textContent=extension?'探索性補強 · 2026-11-23':'E1 封存評估 · 2026-11-16';
   document.querySelector('h1 + p').textContent=extension?'依各項原始紀錄檢查跨資料與時間轉移的限制。':'比較同一組封存測試的表現與有限查核量的效益。';
   for(const b of document.querySelectorAll('[data-research-version]'))b.setAttribute('aria-pressed',String(b.dataset.researchVersion===version));
   const u=new URL(location.href);if(extension)u.searchParams.set('research','extension');else{u.searchParams.delete('research');u.hash='';}history.replaceState({},'',u);
 }
 for(const b of document.querySelectorAll('[data-research-version]'))b.onclick=()=>select(b.dataset.researchVersion);
 const u=new URL(location.href);select(u.searchParams.get('research')==='extension'||u.hash==='#external-tests'?'extension':'e1');
}
setupResearchVersions();
const state = {view:mode==='errors'?'fn':mode==='notes'?'queue':'trend', step:1, page:0};
document.body.dataset.task=mode||'performance';
if(mode){document.querySelector('h1').textContent=mode==='errors'?'誤判案例':'查核紀錄';document.querySelector('h1 + p').textContent=mode==='errors'?'查看模型誤報與漏掉的測試帳戶，再從交易證據核對。':'你在「開始分析」的查核清單與「誤判案例」查過的帳戶都會列在這裡：查核狀態、備註與引用的交易。';}
for(const kind of ['fp','fn']) $('#case-'+kind).onclick=()=>{state.view=kind;state.page=0;render();};
// 查核紀錄: every account the user reviewed on 查核清單 (saved in this browser as aml-case/<sha>/<version>/<id>).
const reviewStates=['待查','已查看','需補資料'];
function readDrafts(){
 const list=[];
 for(const key of Object.keys(localStorage).filter(k=>k.startsWith('aml-case/'))){
   let draft;try{draft=JSON.parse(localStorage.getItem(key));}catch{continue}
   if(!draft||typeof draft!=='object')continue;
   const parts=key.split('/');
   list.push({key,account:parts.at(-1),sha:parts[1]||'',version:parts.slice(2,-1).join('/'),status:draft.status||'待查',note:draft.note||'',evidence:draft.evidence||'',source:draft.source||'',updated:draft.updated||''});
 }
 return list.sort((a,b)=>(b.updated||'').localeCompare(a.updated||'')||Number(a.account)-Number(b.account));
}
function cell(text,className){const td=document.createElement('td');td.textContent=text;if(className)td.className=className;return td;}
// 誤判案例 的查核狀態與備註（aml-overview-review-v1，鍵為 setting/seed/model/帳戶）；與查核清單分開保存。
const errorStoreKey='aml-overview-review-v1';
const errorModelName={graphsage:'GraphSAGE',xgboost:'XGBoost',rule_based:'規則式'};
function readErrorReviews(){
 let store={};try{store=JSON.parse(localStorage.getItem(errorStoreKey))||{};}catch{return {store:{},list:[]}}
 const list=[];
 for(const [key,n] of Object.entries(store)){
   if(!n||typeof n!=='object')continue;
   const [setting,seed,model,account]=key.split('/');
   if(account===undefined)continue;
   const status=n.status==='已檢視'?'已查看':(n.status||'');
   list.push({key,setting,seed,model,account,status:status||'未設定',note:n.observation||''});
 }
 return {store,list:list.sort((a,b)=>a.key.localeCompare(b.key,undefined,{numeric:true}))};
}
function showDrafts(){
 const area=$('#import-notes');area.replaceChildren();
 const all=readDrafts(),errors=readErrorReviews(),filter=area.dataset.filter||'';
 const head=document.createElement('div');head.className='panelhead';
 const title=document.createElement('h2');title.textContent='我查過的帳戶';head.append(title);
 const back=document.createElement('a');back.href='../analyze/?ui=workspace4';back.className='review-back';back.textContent='回到查核清單';head.append(back);
 area.append(head);
 if(!all.length&&!errors.list.length){
   const empty=document.createElement('p');empty.className='review-empty';
   empty.textContent='還沒有查核紀錄。到「開始分析」的查核清單打開帳戶，設定查核狀態、寫備註或引用交易後，就會出現在這裡；在「誤判案例」設定的查核狀態也會列出。';
   area.append(empty);return;
 }
 const total=all.length+errors.list.length;
 const counts=document.createElement('div');counts.className='review-counts';
 const select=document.createElement('select');select.id='review-status-filter';select.setAttribute('aria-label','依查核狀態篩選');
 select.add(new Option('全部狀態（'+total+'）',''));
 for(const s of reviewStates){const n=all.filter(d=>d.status===s).length+errors.list.filter(d=>d.status===s).length;select.add(new Option(s+'（'+n+'）',s));}
 select.value=filter;select.onchange=()=>{area.dataset.filter=select.value;showDrafts();};
 const label=document.createElement('label');label.textContent='查核狀態 ';label.append(select);counts.append(label);
 const exportBtn=document.createElement('button');exportBtn.className='outline';exportBtn.textContent='匯出查核紀錄 CSV';
 exportBtn.onclick=()=>{
   const q=v=>'"'+String(v).replaceAll('"','""')+'"';
   const rows=[['account','data','data_sha256','model_version','status','note','evidence','updated','page'],
     ...all.map(d=>[d.account,d.source,d.sha,d.version,d.status,d.note,d.evidence,d.updated,'查核清單']),
     ...errors.list.map(d=>[d.account,'E1 封存測試組',`${d.setting} / seed ${d.seed}`,errorModelName[d.model]||d.model,d.status,d.note,'','','誤判案例'])];
   const blob=new Blob(['﻿'+rows.map(r=>r.map(q).join(',')).join('\n')],{type:'text/csv;charset=utf-8'});
   const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='aml-review-records.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
 };
 const clearBtn=document.createElement('button');clearBtn.className='textbutton';clearBtn.textContent='清除全部紀錄';
 clearBtn.onclick=()=>{if(!confirm('要刪除這個瀏覽器裡全部 '+total+' 筆查核紀錄（含誤判案例）嗎？刪除後無法復原。'))return;for(const d of all)localStorage.removeItem(d.key);localStorage.removeItem(errorStoreKey);showDrafts();};
 counts.append(exportBtn,clearBtn);area.append(counts);
 const section=(text)=>{const h=document.createElement('h3');h.className='review-section';h.textContent=text;area.append(h);};
 if(all.length){
   if(errors.list.length)section('查核清單（'+all.length+'）');
   const rows=filter?all.filter(d=>d.status===filter):all;
   const wrap=document.createElement('div');wrap.className='tablewrap';
   const table=document.createElement('table');table.className='review-table';
   table.innerHTML='<thead><tr><th>帳戶</th><th>資料</th><th>查核狀態</th><th>備註</th><th>引用的交易</th><th>最後更新</th><th>操作</th></tr></thead>';
   const body=document.createElement('tbody');
   for(const d of rows){
     const tr=document.createElement('tr');
     tr.append(cell('#'+d.account),cell(d.source||('資料指紋 '+d.sha.slice(0,8))),cell(d.status,'review-state review-'+reviewStates.indexOf(d.status)),cell(d.note||'—'),cell(d.evidence||'—','review-evidence'),cell(d.updated?new Date(d.updated).toLocaleString('zh-TW',{hour12:false}):'—'));
     const action=document.createElement('td');const del=document.createElement('button');del.className='textbutton';del.textContent='刪除';del.setAttribute('aria-label','刪除帳戶 #'+d.account+' 的查核紀錄');
     del.onclick=()=>{if(!confirm('要刪除帳戶 #'+d.account+' 的查核紀錄嗎？'))return;localStorage.removeItem(d.key);showDrafts();};
     action.append(del);tr.append(action);body.append(tr);
   }
   if(!rows.length)body.innerHTML='<tr><td colspan="7">沒有符合這個狀態的帳戶。</td></tr>';
   table.append(body);wrap.append(table);area.append(wrap);
 }
 if(errors.list.length){
   section('誤判案例（'+errors.list.length+'）');
   const rows=filter?errors.list.filter(d=>d.status===filter):errors.list;
   const wrap=document.createElement('div');wrap.className='tablewrap';
   const table=document.createElement('table');table.className='review-table';
   table.innerHTML='<thead><tr><th>帳戶</th><th>資料</th><th>查核狀態</th><th>備註</th><th>操作</th></tr></thead>';
   const body=document.createElement('tbody');
   for(const d of rows){
     const tr=document.createElement('tr');
     tr.append(cell('#'+d.account),cell(`E1 封存測試組 · ${d.setting} · seed ${d.seed} · ${errorModelName[d.model]||d.model}`),cell(d.status,'review-state review-'+reviewStates.indexOf(d.status)),cell(d.note||'—'));
     const action=document.createElement('td');action.className='review-actions';
     const open=document.createElement('a');open.className='textbutton';open.textContent='到誤判案例';
     open.href='./?mode=errors&setting='+encodeURIComponent(d.setting)+'&seed='+encodeURIComponent(d.seed)+'&model='+encodeURIComponent(d.model);
     const del=document.createElement('button');del.className='textbutton';del.textContent='刪除';del.setAttribute('aria-label','刪除帳戶 #'+d.account+' 的誤判案例查核紀錄');
     del.onclick=()=>{if(!confirm('要刪除帳戶 #'+d.account+' 在誤判案例的查核紀錄嗎？'))return;const {store}=readErrorReviews();delete store[d.key];localStorage.setItem(errorStoreKey,JSON.stringify(store));showDrafts();};
     action.append(open,del);tr.append(action);body.append(tr);
   }
   if(!rows.length)body.innerHTML='<tr><td colspan="5">沒有符合這個狀態的帳戶。</td></tr>';
   table.append(body);wrap.append(table);area.append(wrap);
 }
 const note=document.createElement('p');note.className='review-foot';note.textContent='紀錄只存在這個瀏覽器，不會上傳或同步到其他裝置。要修改備註，請回到「開始分析」的查核清單或「誤判案例」打開該帳戶；兩邊的紀錄分開保存，因為誤判案例使用 E1 封存測試結果，查核清單使用你匯入或試查的資料。換電腦或清除瀏覽器資料前，請先匯出。';area.append(note);
}
if(mode==='notes'){$('#dashboard').hidden=false;showDrafts();window.addEventListener('storage',showDrafts);}
const pageSize = 20;
let evaluation, network, current, edges, bins;
let notes = {};
// 舊版狀態「已檢視」與查核清單的「已查看」統一
const normalizeNotes = value => { for (const n of Object.values(value)) if (n && n.status === '已檢視') n.status = '已查看'; return value; };
try { notes = normalizeNotes(JSON.parse(localStorage.getItem('aml-overview-review-v1')) || {}); } catch {}
const selection = () => [$('#setting').value, $('#seed').value, $('#model').value];
const key = id => [...selection(),id].join('/');
const table = (headers, values) => {
  const wrapper = document.createElement('div');
  wrapper.className = 'tablewrap';
  wrapper.tabIndex = 0;
  const el = document.createElement('table');
  el.createTHead().insertRow().append(...headers.map(label => {
    const th = document.createElement('th'); th.textContent = label; return th;
  }));
  const body = el.createTBody();
  values.forEach(row => {
    const tr = body.insertRow();
    row.forEach(value => { const cell = tr.insertCell(); cell.append(value); });
  });
  wrapper.append(el);
  return wrapper;
};
function populate() {
  const [setting,seed,model] = selection();
  const currentUrl=new URL(location.href);for(const [k,v] of Object.entries({setting,seed,model}))currentUrl.searchParams.set(k,v);history.replaceState({},'',currentUrl);
  current = evaluation[setting][seed];
  const labels = modelName;
  $('#comparison').replaceChildren(table(['模型','AP（平均精確度）','前 100 名精確率','前 100 名召回率','F1'], Object.entries(labels).map(([key,name])=>{
    const m=current.metrics[key],k=m.top_k['100'];
    return [name,m.pr_auc.toFixed(4),(100*k.precision).toFixed(1)+'%',(100*k.recall).toFixed(1)+'%',m.f1.toFixed(4)];
  })));
  const ids = new Set(current.rows.map(row => row[0]));
  edges = network.edges.filter(([a,b]) => ids.has(a) || ids.has(b));
  bins = timeline(edges);
  const positives = current.rows.filter(row => row[1] === 1).length;
  const alerts = current.rows.filter(row => row[columns[model][1]] === 1).length;
  $('#stats').innerHTML = [['測試帳戶',current.rows.length],['有標記／未標記',format(positives)+' / '+format(current.rows.length-positives)],['相關交易',edges.length],['提示帳戶',alerts]].map(([label,value]) => `<div class="stat"><span>${label}</span><strong>${typeof value === 'number' ? format(value) : value}</strong></div>`).join('');
  $('#status').textContent = `2026-11-16 封存 E1 ${setting} · seed ${seed} · 門檻 ${current.metrics[model].threshold.toFixed(5)} · 測試帳戶標記`;
  const [[tn, fp], [fn, tp]] = current.metrics[model].confusion_matrix;
  $('#plain-summary').textContent=format(tp+fn)+' 個有標記帳戶中，找到 '+format(tp)+' 個、漏掉 '+format(fn)+' 個，另有 '+format(fp)+' 個誤報。資料來源為所選封存測試組。';
  const pct = n => (100*n).toFixed(2)+'%';
  const performance = [
    ['整體正確率', pct((tp+tn)/current.rows.length)],
    ['找到標記帳戶的比例（召回率）', pct(tp/(tp+fn))],
    ['誤報帳戶', format(fp)],
    ['漏掉的有標記帳戶', format(fn)],
  ];
  $('#performance').innerHTML = performance.map(([label,value]) =>
    `<div><span>${label}</span><strong>${value}</strong></div>`).join('');
  for(const [index,kind] of (performanceOnly ? [] : [[2,'fp'],[3,'fn']])){
    const card=$('#performance').children[index];
    const button=document.createElement('button');
    button.className='outline';button.textContent='查看案例';
    button.setAttribute('aria-label',performance[index][0]+'：查看案例');
    button.onclick=()=>{state.view=kind;state.page=0;render();$('#review-title').focus();};
    card.append(button);
  }
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const recallCard = $('#performance').children[1];
  recallCard.classList.add('recall-card');
  recallCard.style.setProperty('--recall', (100 * recall) + '%');
  $('#benchmark').textContent = `如果模型一個帳戶都不提示，整體正確率也有 ${pct(1-positives/current.rows.length)}，但會漏掉全部 ${format(positives)} 個有標記帳戶。`;
  const sorted=[...current.rows].sort((a,b)=>b[columns[model][0]]-a[columns[model][0]]||a[0]-b[0]);
  function updateBudget(){
    state.budgetRows=sorted.slice(0,Number($('#budget').value));
    const found=state.budgetRows.filter(r=>r[1]===1).length;
    $('#budget-result').textContent='依模型分數查前 '+state.budgetRows.length+' 戶，可找到 '+found+' 個有標記帳戶，還有 '+(positives-found)+' 戶未納入。';
  }
  updateBudget();$('#budget').onchange=()=>{updateBudget();state.page=0;render();};
  function review(kind){state.view=kind;state.page=0;render();$('#review-title').focus();}
  if (!performanceOnly) {
  $('#budget-open').onclick=()=>review('budget');
  $('#outcome-links').replaceChildren(...[['alerts','全部提示',alerts],['tp','提示且有標記',tp],['fn','漏掉',fn]].map(([kind,label,n])=>{
    const b=document.createElement('button');b.className='outline';b.textContent=label+' '+n+' 戶';b.onclick=()=>review(kind);return b;
  }));
  }
  const source=$('#run-source');source.textContent='封存研究測試組 · E1 '+setting+' · seed '+seed+' · '+modelName[model]+' ';
  const inspect=document.createElement('button');inspect.className='outline';inspect.textContent='查看這次訓練與選參紀錄';source.append(inspect);
  inspect.id='inspect-run';inspect.onclick=async()=>{const area=$('#run-detail');area.textContent='讀取中…';
    try{const response=await fetch('./run-records.json');if(!response.ok)throw Error();const run=(await response.json())[setting+'-'+seed];if(selection().join()!==[setting,seed,model].join())return;
    area.textContent=run.source+' · '+modelName[model]+' · '+(model==='xgboost'?'依驗證組 AP 選取，採用 '+run.selection.best_params.n_estimators+' 棵樹。':model==='rule_based'?'依固定規則產生排序。':'依驗證表現從 '+run.graphsage.training_config.epochs+' 輪選取第 '+run.graphsage.training_config.selected_epoch+' 輪。選取依據：'+run.graphsage.training_config.selection);
    const exportBtn=document.createElement('button');exportBtn.textContent='下載此實驗紀錄';exportBtn.className='outline';exportBtn.onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(run,null,2)],{type:'application/json'}));const l=document.createElement('a');l.href=u;l.download=run.source+'.json';l.click();setTimeout(()=>URL.revokeObjectURL(u),2000);};area.append(exportBtn);
    }catch{area.textContent='紀錄讀取失敗，請再試一次。';}};
  $('#run-detail').replaceChildren();
  const record=document.createElement('a');record.href='../lab/evaluation.json';record.download='evaluation.json';record.textContent='下載本次結果所在的封存紀錄';source.append(record);
  if(setting==='S2' && model==='xgboost'){const t=document.createElement('a');t.href='../lab/?stage=training&model=xgb&seed='+seed;t.textContent='　查看這次訓練';source.append(t);}
  else source.append(model==='rule_based'?' · 規則式沒有訓練輪次。':' · 此版本未提供可核對的逐輪訓練曲線。');
  state.page = 0;
  render();
}
function draw() {
  const canvas = $('#chart');
  if (!canvas || !canvas.clientWidth || !bins) return;
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  canvas.width = w*scale; canvas.height = h*scale;
  const ctx = canvas.getContext('2d'); ctx.scale(scale,scale);
  const max = Math.max(1,...bins.map(b=>b.count));
  const x = i => 55+i*(w-75)/148;
  const y = count => h-28-count*(h-48)/max;
  ctx.font = '14px sans-serif'; ctx.fillStyle = '#465a3a';
  for (const count of [0, Math.round(max/2),max]) {
    ctx.fillText(format(count),2,y(count)+4);
    ctx.strokeStyle='#dce6d4'; ctx.beginPath(); ctx.moveTo(55,y(count)); ctx.lineTo(w-20,y(count)); ctx.stroke();
  }
  ctx.strokeStyle='#587b2f'; ctx.lineWidth=2; ctx.beginPath();
  bins.forEach((b,i)=>i ? ctx.lineTo(x(i),y(b.count)) : ctx.moveTo(x(i),y(b.count)));
  ctx.stroke();
  ctx.fillText('1',55,h-6); ctx.fillText('149',w-44,h-6);
  const selected=state.step-1; ctx.beginPath(); ctx.arc(x(selected),y(bins[selected].count),5,0,Math.PI*2); ctx.fill();
}
function link(id) {
  const el = document.createElement('a');
  el.className = 'rowbutton'; el.textContent = '#'+id;
  el.href = '../lab/?stage=data&account='+id+'&seed='+selection()[1];
  return el;
}
function reviewRows() {
  const [, , model] = selection();
  const [score,pred] = columns[model];
  if(state.view==='budget') return state.budgetRows;
  return current.rows.filter(row => {
    if(state.view==='tp') return row[1]===1 && row[pred]===1;
    if(state.view==='queue') return notes[key(row[0])];
    if(state.view==='fp') return row[1]===0 && row[pred]===1;
    if(state.view==='fn') return row[1]===1 && row[pred]===0;
    return row[pred]===1;
  })
    .sort((a,b)=>b[score]-a[score] || a[0]-b[0]);
}
function saveNote(id,status,observation) {
  const noteKey=key(id);
  const old=notes[noteKey];
  if (!status && !observation) delete notes[noteKey];
  else notes[noteKey]={status,observation};
  try { localStorage.setItem('aml-overview-review-v1',JSON.stringify(notes)); }
  catch { if(old) notes[noteKey]=old; else delete notes[noteKey]; alert('無法保存查核狀態與備註。'); return false; }
  return true;
}
window.addEventListener('storage', event=>{
  if(event.key!==null && event.key!=='aml-overview-review-v1') return;
  try { notes=normalizeNotes(JSON.parse(localStorage.getItem('aml-overview-review-v1'))||{}); } catch {}
  if(current && state.view==='queue') render();
});
function reviewEmpty(){
  const panel=document.createElement('div');
  if(state.view!=='queue'){panel.textContent='這個模型與切分目前沒有符合的帳戶。';return panel;}
  panel.textContent='此模型與切分還沒有加入的帳戶。查核狀態與備註保存在目前的瀏覽器。';
  const groups=new Set(Object.keys(notes).map(key=>key.split('/').slice(0,3).join('/')));
  for(const group of groups){
    const [setting,seed,model]=group.split('/');
    if(!evaluation[setting]?.[seed] || !columns[model]) continue;
    const button=document.createElement('button');
    button.className='outline';button.textContent='查看 '+setting+' · seed '+seed+' · '+modelName[model];
    button.onclick=()=>{for(const [id,value] of Object.entries({setting,seed,model})) $('#'+id).value=value;populate();};
    panel.append(document.createElement('br'),button);
  }
  const start=document.createElement('button');
  start.className='outline';start.textContent='從提示帳戶開始';
  start.onclick=()=>{state.view='alerts';state.page=0;render();$('#review-title').focus();};
  panel.append(document.createElement('br'),start);
  return panel;
}
function render() {
  if (performanceOnly) return;
  for(const kind of ['fp','fn']) $('#case-'+kind).setAttribute('aria-pressed',String(state.view===kind));
  { const [,predCol]=columns[selection()[2]]; const fpCount=current.rows.filter(r=>r[1]===0&&r[predCol]===1).length, fnCount=current.rows.filter(r=>r[1]===1&&r[predCol]===0).length; 
    if(mode==='errors'){
      // 誤判案例：誤報／漏掉做成兩張大卡片，點卡片切換下方清單。
      const alerts=current.rows.filter(r=>r[predCol]===1).length, positives=current.rows.filter(r=>r[1]===1).length;
      const card=(label,count,desc,total)=>`<span class="case-label">${label}</span><strong class="case-count">${format(count)}</strong><span class="case-desc">${desc}</span><span class="case-total">${total}</span>`;
      $('#case-fp').innerHTML=card('誤報',fpCount,'模型提示了，但帳戶未標記','提示帳戶共 '+format(alerts)+' 個');
      $('#case-fn').innerHTML=card('漏掉',fnCount,'帳戶有標記，但模型沒有提示','有標記帳戶共 '+format(positives)+' 個');
    } else { $('#case-fp').textContent=`誤報（${format(fpCount)}）`; $('#case-fn').textContent=`漏掉（${format(fnCount)}）`; }
  }
  for (const view of ['trend','alerts','queue']) $('#'+view).setAttribute('aria-pressed',String(state.view===view));
  $('#timeline').hidden=state.view!=='trend';
  $('#review').hidden=state.view==='trend';
  if (state.view==='trend') {
    const selected=edges.filter(row=>row[3]===state.step);
    $('#count').textContent=format(selected.length)+' 筆 · 顯示前 100 筆';
    $('#step').value=state.step;
    $('#transactions').replaceChildren(table(['來源','去向','金額'],selected.slice(0,100).map(([a,b,value])=>[link(a),link(b),format(value)])));
    draw(); return;
  }
  const all=reviewRows(), pages=Math.max(1,Math.ceil(all.length/pageSize));
  state.page=Math.min(state.page,pages-1);
  $('#review-title').textContent=({budget:'依查核量排序的帳戶',tp:'提示且有標記的帳戶',queue:'我加入的帳戶',fp:'誤報案例：模型提示、帳戶未標記',fn:'漏掉案例：模型未提示、帳戶有標記'})[state.view]||'提示帳戶';
  const [score]=columns[selection()[2]], threshold=current.metrics[selection()[2]].threshold;
  // 與門檻差距：正值＝達到門檻（被提示），負值＝差多少才會被提示。
  const gap=v=>{const d=v-threshold;return (d>=0?'+':'−')+Math.abs(d).toFixed(5);};
  $('#rows').replaceChildren(all.length ? table(['帳戶','模型分數','與門檻差距','查核狀態','備註','操作'],all.slice(state.page*pageSize,(state.page+1)*pageSize).map(row=>{
    const id=row[0], saved=notes[key(id)] || {};
    const select=document.createElement('select'); select.setAttribute('aria-label',`帳戶 ${id} 查核狀態`);
    for (const status of ['', '待查','已查看','需補資料']) select.add(new Option(status||'未加入',status));
    select.value=saved.status||'';
    const textarea=document.createElement('textarea'); textarea.rows=2; textarea.maxLength=1000;
    textarea.setAttribute('aria-label',`帳戶 ${id} 備註`); textarea.value=saved.observation||'';
    const button=document.createElement('button'); button.className='outline'; button.textContent='儲存';
    button.onclick=()=>{if(saveNote(id,select.value,textarea.value.trim())){if(state.view==='queue'&&!notes[key(id)])render();else button.textContent='已儲存';}};
    const inspect=document.createElement('button');inspect.className='outline';inspect.textContent='#'+id;
    inspect.onclick=()=>openTestCase(row);
    return [inspect,fmtScore(row[score]),gap(row[score]),select,textarea,button];
  })) : reviewEmpty());
  $('#page').textContent=`${state.page+1} / ${pages} 頁 · ${all.length} 個帳戶`;
  $('#export').disabled=!all.length;
  $('#prev').disabled=!state.page; $('#next').disabled=state.page+1>=pages;
}
for (const name of ['setting','seed','model']) $('#'+name).onchange=populate;
for(const kind of ['fp','fn']) $('#case-'+kind).setAttribute('aria-pressed',String(state.view===kind));
  for (const view of ['trend','alerts','queue']) $('#'+view).onclick=()=>{state.view=view;state.page=0;render();};
for (const [button,delta] of [['prev',-1],['next',1]]) $('#'+button).onclick=()=>{state.page+=delta;render();};
$('#step').onchange=e=>{state.step=Number(e.target.value);render();};
$('#chart').onclick=e=>{const rect=e.target.getBoundingClientRect();state.step=1+Math.round(148*Math.max(0,Math.min(1,(e.clientX-rect.left-55)/(rect.width-75))));render();};
$('#export').onclick=()=>{
  const [setting,seed,model]=selection(), [score]=columns[model];
  const threshold=current.metrics[model].threshold;
  const rows=[['setting','seed','model','account','score','threshold','status','observation'],...reviewRows().map(row=>{
    const note=notes[key(row[0])]||{}; return [setting,seed,model,row[0],row[score],threshold,note.status||'',note.observation||''];
  })];
  const csv=rows.map(row=>row.map(value=>{let s=String(value);if(/^[\s]*[=+@-]/.test(s)||/^[\t\r\n]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';}).join(',')).join('\n');
  const url=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a'); a.href=url; a.download='aml-review.csv'; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
};
const read = async url => {const r=await fetch(url);if(!r.ok)throw Error();return r.json();};
try {
  [evaluation,network]=await Promise.all([read('../lab/evaluation.json'),read('../network.json')]);
  for(let i=1;i<=149;i++) $('#step').add(new Option(`時間步 ${i}`,i));
  const params = new URLSearchParams(location.search);
  for (const id of ['setting', 'seed', 'model']) {
    const select = $('#'+id);
    if ([...select.options].some(option => option.value === params.get(id))) select.value = params.get(id);
  }
  if (performanceOnly) {
    for (const id of ['review-controls', 'timeline', 'review', 'budget-open', 'outcome-links']) $('#'+id).remove();
  }
  $('#dashboard').hidden=false; const query=new URLSearchParams(location.search);for(const id of ['setting','model','seed']){const element=$('#'+id),v=query.get(id);if([...element.options].some(o=>o.value===v))element.value=v;}populate();if(query.get('run')==='1')$('#inspect-run').click(); if(!performanceOnly && new URLSearchParams(location.search).get('case')==='fn'){state.view='fn';render();const first=reviewRows()[0];if(first)openTestCase(first);} if (!performanceOnly) new ResizeObserver(draw).observe($('#chart'));
} catch { $('#status').textContent='無法載入封存研究資料。請重新整理頁面。'; }

try {
  const evidence=await read('followup.json');
  function aggregate(values) {
    const mean=values.reduce((a,b)=>a+b,0)/values.length;
    const sd=Math.sqrt(values.reduce((sum,v)=>sum+(v-mean)**2,0)/(values.length-1));
    return mean.toFixed(4)+' ± '+sd.toFixed(4);
  }
  $('#temporal-results').append(table(['模型','晚期測試組 AP','前 100 名召回率','固定門檻 F1'],
    Object.entries({rule_based:modelName.rule_based,xgboost:modelName.xgboost,graphsage:modelName.graphsage}).map(([key,name])=>{
      const scores=evidence.runs.map(run=>run[key]);
      return [name,aggregate(scores.map(m=>m.pr_auc)),aggregate(scores.map(m=>m.top_k['100'].recall)),aggregate(scores.map(m=>m.f1))];
    })));
  $('#pattern-results').append(table(['帳戶','不同匯入來源','同一時間步最多來源','與重要邊重疊的來源數','依時間前進的三帳戶迴路'],
    evidence.cases.map(c=>[link(c.account),c.senders,c.peak_same_step,c.overlap,c.cycle.length?c.cycle.join(" → "):"未發現依時間前進的三帳戶循環轉帳"])));
} catch { for(const id of ['temporal-results','pattern-results']) $('#'+id).textContent='補充實驗資料未能載入，請重新整理。'; }

function openTestCase(row){
  const [setting,seed,model]=selection(),[score,pred]=columns[model],id=row[0];
  const facts=[
    ['資料來源',`封存 E1 測試組 · ${setting} · seed ${seed}`],['模型',modelName[model]],
    ['帳戶標記',Number(row[1])===1?'有標記':'未標記'],['模型判定',row[pred]?'有提示':'未提示'],
    ['模型分數／門檻',fmtScore(row[score])+'／'+current.metrics[model].threshold.toFixed(5)]
  ];
  const related=edges.filter(([a,b])=>a===id||b===id);
  const examples=related.slice(0,3).map(([a,b,v,t])=>`時間步 ${t}：#${a} → #${b}，金額 ${v}`);
  const evidence=[`帳戶相關交易共 ${related.length} 筆；以下節選前 ${Math.min(3,related.length)} 筆。可到研究過程查看完整交易。`,...examples].join('\n');
  const dialog=$('#test-case');
  dialog.querySelector('h2').textContent='封存研究測試組 · 帳戶 #'+id;
  $('#test-context').textContent=row[pred]===row[1]?'模型判定與帳戶標記一致':row[pred]?'誤報：模型提示，帳戶未標記':'漏掉：模型未提示，帳戶有標記';
  $('#test-facts').replaceChildren(table(['項目','本次條件'],facts),table(['同一帳戶','模型分數','門檻','判定'],Object.entries(columns).map(([m,[s,p]])=>[modelName[m],fmtScore(row[s]),current.metrics[m].threshold.toFixed(5),row[p]?(row[1]?'找到':'誤報'):(row[1]?'漏掉':'未提示')])));
  $('#test-transactions').textContent=evidence+'\n';
  const research=link(id);research.textContent='在研究過程追查此帳戶';$('#test-transactions').append(research);
  $('#test-report').onclick=()=>exportReport(id,facts,evidence,notes[key(id)]?.observation,'封存測試使用模擬帳戶標記。交易節錄供查核，無法單獨解釋模型判定。');
  dialog.showModal();
}
