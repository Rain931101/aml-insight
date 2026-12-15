const $ = selector => document.querySelector(selector);
const format = value => value.toLocaleString('zh-TW');
const columns = {graphsage:[2,3], xgboost:[4,5], rule_based:[6,7]};
const modelName = {graphsage:'GraphSAGE', xgboost:'XGBoost', rule_based:'規則式'};
const mode = new URLSearchParams(location.search).get('mode');
const performanceOnly = mode !== 'notes';
if (performanceOnly) document.querySelector('h1 + p').textContent = '比較固定門檻下的模型表現、查核量與跨資料測試結果。';

function setupResearchVersions(){
 if(!performanceOnly){
   // 查核紀錄不顯示版本切換；延伸研究請到「模型準確度」查看。
   $('#research-versions').hidden=true;$('#research-version-help').hidden=true;
   return;
 }
 const dashboard=$('#dashboard'),extra=document.createElement('section');extra.id='supplementary-research';extra.className='supplementary-research';
 for(const element of [$('#external-tests'),$('#temporal-results').closest('.panel'),$('#pattern-results').closest('.panel')])extra.append(element);
 dashboard.append(extra);
 $('#research-versions').hidden=false;$('#research-version-help').hidden=false;
 function select(version){
   const extension=version==='extension';extra.hidden=!extension;
   for(const element of [$('#evaluation-controls'),$('#stats'),$('.performance'),$('#model-details')])element.hidden=extension;
   $('#status').hidden=extension||!$('#status').textContent;
   // 版本說明只在延伸研究顯示；主要結果的版本說明在名詞小幫手。
   $('#research-version-help').hidden=!extension;
   $('#research-version-help').textContent=extension?'延伸研究（2026-11-23 之後的追加實驗）：每個區塊使用各自標示的資料與模型設定，不能與主要結果混成同一次結果。':'';
   document.querySelector('h1').textContent=extension?'延伸研究':'模型抓得到多少？';
   document.querySelector('h1 + p').textContent=extension?'依各項原始紀錄檢查跨資料與時間轉移的限制。':'比較同一組封存測試的表現與有限查核量的效益。';
   for(const b of document.querySelectorAll('[data-research-version]'))b.setAttribute('aria-pressed',String(b.dataset.researchVersion===version));
   const u=new URL(location.href);if(extension)u.searchParams.set('research','extension');else{u.searchParams.delete('research');u.hash='';}history.replaceState({},'',u);
 }
 for(const b of document.querySelectorAll('[data-research-version]'))b.onclick=()=>select(b.dataset.researchVersion);
 const u=new URL(location.href);select(u.searchParams.get('research')==='extension'||u.hash==='#external-tests'?'extension':'e1');
}
setupResearchVersions();
document.body.dataset.task=performanceOnly?'performance':'notes';
if(!performanceOnly){document.querySelector('h1').textContent='查核紀錄';document.querySelector('h1 + p').textContent='你在「開始分析」的查核清單查過的帳戶都會列在這裡：查核狀態、備註與引用的交易。';}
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
function showDrafts(){
 const area=$('#import-notes');area.replaceChildren();
 const all=readDrafts(),filter=area.dataset.filter||'';
 const head=document.createElement('div');head.className='panelhead';
 const title=document.createElement('h2');title.textContent='我查過的帳戶';head.append(title);
 const back=document.createElement('a');back.href='../analyze/?ui=workspace4';back.className='review-back';back.textContent='回到查核清單';head.append(back);
 area.append(head);
 if(!all.length){
   const empty=document.createElement('p');empty.className='review-empty';
   empty.textContent='還沒有查核紀錄。到「開始分析」的查核清單打開帳戶，設定查核狀態、寫備註或引用交易後，就會出現在這裡。';
   area.append(empty);return;
 }
 const total=all.length;
 const counts=document.createElement('div');counts.className='review-counts';
 const select=document.createElement('select');select.id='review-status-filter';select.setAttribute('aria-label','依查核狀態篩選');
 select.add(new Option('全部狀態（'+total+'）',''));
 for(const s of reviewStates){const n=all.filter(d=>d.status===s).length;select.add(new Option(s+'（'+n+'）',s));}
 select.value=filter;select.onchange=()=>{area.dataset.filter=select.value;showDrafts();};
 const label=document.createElement('label');label.textContent='查核狀態 ';label.append(select);counts.append(label);
 const exportBtn=document.createElement('button');exportBtn.className='outline';exportBtn.textContent='匯出查核紀錄 CSV';
 exportBtn.onclick=()=>{
   const q=v=>'"'+String(v).replaceAll('"','""')+'"';
   const rows=[['account','data','data_sha256','model_version','status','note','evidence','updated','page'],
     ...all.map(d=>[d.account,d.source,d.sha,d.version,d.status,d.note,d.evidence,d.updated,'查核清單'])];
   const blob=new Blob(['﻿'+rows.map(r=>r.map(q).join(',')).join('\n')],{type:'text/csv;charset=utf-8'});
   const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='aml-review-records.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
 };
 const clearBtn=document.createElement('button');clearBtn.className='textbutton';clearBtn.textContent='清除全部紀錄';
 clearBtn.onclick=()=>{if(!confirm('要刪除這個瀏覽器裡全部 '+total+' 筆查核紀錄嗎？刪除後無法復原。'))return;for(const d of all)localStorage.removeItem(d.key);localStorage.removeItem('aml-overview-review-v1');showDrafts();};
 counts.append(exportBtn,clearBtn);area.append(counts);
 if(all.length){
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
 const note=document.createElement('p');note.className='review-foot';note.textContent='紀錄只存在這個瀏覽器，不會上傳或同步到其他裝置。要修改備註，請回到「開始分析」的查核清單打開該帳戶。換電腦或清除瀏覽器資料前，請先匯出。';area.append(note);
}
if(mode==='notes'){$('#dashboard').hidden=false;showDrafts();window.addEventListener('storage',showDrafts);}
let evaluation, network, current, edges;
const selection = () => [$('#setting').value, $('#seed').value, $('#model').value];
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
  const positives = current.rows.filter(row => row[1] === 1).length;
  const alerts = current.rows.filter(row => row[columns[model][1]] === 1).length;
  $('#stats').innerHTML = [['測試帳戶',current.rows.length],['有標記／未標記',format(positives)+' / '+format(current.rows.length-positives)],['相關交易',edges.length],['提示帳戶',alerts,'分數達門檻 '+current.metrics[model].threshold.toFixed(5)]].map(([label,value,note]) => `<div class="stat"><span>${label}</span><strong>${typeof value === 'number' ? format(value) : value}</strong>${note?`<small class="stat-note">${note}</small>`:''}</div>`).join('');
  // 載入完成後不再顯示狀態列：設定與 seed 在上方選單，門檻寫在「提示帳戶」卡片與清單欄名，版本說明在名詞小幫手。
  $('#status').textContent = ''; $('#status').hidden = true;
  const [[tn, fp], [fn, tp]] = current.metrics[model].confusion_matrix;
  const pct = n => (100*n).toFixed(2)+'%';
  const performance = [
    ['整體正確率', pct((tp+tn)/current.rows.length)],
    ['找到標記帳戶的比例（召回率）', pct(tp/(tp+fn))],
    ['誤報帳戶', format(fp)],
    ['漏掉的有標記帳戶', format(fn)],
  ];
  $('#performance').innerHTML = performance.map(([label,value]) =>
    `<div><span>${label}</span><strong>${value}</strong></div>`).join('');
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const recallCard = $('#performance').children[1];
  recallCard.classList.add('recall-card');
  recallCard.style.setProperty('--recall', (100 * recall) + '%');
  $('#benchmark').textContent = `如果模型一個帳戶都不提示，整體正確率也有 ${pct(1-positives/current.rows.length)}，但會漏掉全部 ${format(positives)} 個有標記帳戶。`;
  const sorted=[...current.rows].sort((a,b)=>b[columns[model][0]]-a[columns[model][0]]||a[0]-b[0]);
  function updateBudget(){
    const rows=sorted.slice(0,Number($('#budget').value));
    const found=rows.filter(r=>r[1]===1).length;
    $('#budget-result').textContent='依模型分數查前 '+rows.length+' 戶，其中 '+found+' 戶有標記；其餘 '+(positives-found)+' 個有標記帳戶在前 '+rows.length+' 戶之外。';
  }
  updateBudget();$('#budget').onchange=updateBudget;
}
function link(id) {
  const el = document.createElement('a');
  el.className = 'rowbutton'; el.textContent = '#'+id;
  el.href = '../lab/?stage=data&account='+id+'&seed='+selection()[1];
  return el;
}
for (const name of ['setting','seed','model']) $('#'+name).onchange=populate;
const read = async url => {const r=await fetch(url);if(!r.ok)throw Error();return r.json();};
try {
  [evaluation,network]=await Promise.all([read('../lab/evaluation.json'),read('../network.json')]);
  const params = new URLSearchParams(location.search);
  for (const id of ['setting', 'seed', 'model']) {
    const select = $('#'+id);
    if ([...select.options].some(option => option.value === params.get(id))) select.value = params.get(id);
  }
  $('#dashboard').hidden=false; const query=new URLSearchParams(location.search);for(const id of ['setting','model','seed']){const element=$('#'+id),v=query.get(id);if([...element.options].some(o=>o.value===v))element.value=v;}populate();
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
