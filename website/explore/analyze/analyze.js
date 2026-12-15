import {saveSession, restoreSession, clearSession} from './analysis-session.mjs';
import {exportReport} from '../case-report.js';
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
// Model scores: never show a rounded 1 or 0, which reads as certainty.
function fmtScore(v,d=5){const s=v.toFixed(d);if(v<1&&s===(1).toFixed(d))return '> 0.'+'9'.repeat(d);if(v>0&&s===(0).toFixed(d))return '< 0.'+'0'.repeat(d-1)+'1';return s}
const esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const caseNotes = new Map();
let activeFeature = '', sampleSource = false, splitInfo = null;
const splitName={train:'訓練組',validation:'驗證組',test:'測試組'};
const splitOf=id=>splitInfo?(splitInfo.test.has(id)?'test':splitInfo.validation.has(id)?'validation':'train'):'';
let lastAudit=null,ready=false,txText='',nodeText='',result=null,page=0,selected=null,busy=false,generation=0,detailView='reason',scrollLock=null;
const names={in_tx_count:'流入筆數',out_tx_count:'流出筆數',active_step_count:'活躍時間步',mean_interarrival_steps:'平均事件間隔',median_interarrival_steps:'事件間隔中位數',in_degree:'來源帳戶數',out_degree:'去向帳戶數',neighbor_count:'相鄰帳戶數',local_density:'鄰居局部密度',two_hop_neighbor_count:'二階鄰居數'};
// 帳戶特徵的顯示格式：筆數與個數顯示整數，事件間隔加上單位；模型輸入值不變。
const intFeatures=new Set(['in_tx_count','out_tx_count','active_step_count','in_degree','out_degree','neighbor_count','two_hop_neighbor_count']);
const stepFeatures=new Set(['mean_interarrival_steps','median_interarrival_steps']);
let medianCache={source:null,values:{}};
// 全體帳戶中位數：用本次分析中所有帳戶的同一特徵計算，讓使用者判斷數值偏高或偏低。
function featureMedian(k){if(!result)return null;if(medianCache.source!==result)medianCache={source:result,values:{}};if(!(k in medianCache.values)){const v=result.rows.map(r=>r.features?.[k]).filter(Number.isFinite).sort((a,b)=>a-b);medianCache.values[k]=v.length?(v.length%2?v[(v.length-1)/2]:(v[v.length/2-1]+v[v.length/2])/2):null}return medianCache.values[k]}
function medianNote(k){const m=featureMedian(k);if(m==null)return '';const text=intFeatures.has(k)&&!Number.isInteger(m)?(stepFeatures.has(k)?m.toFixed(3)+' 時間步':m.toFixed(1)):fmtFeature(k,m);return `<small class="median-note">全體中位數 ${text}</small>`}
function fmtFeature(k,v){if(intFeatures.has(k)&&Number.isInteger(v))return v.toLocaleString('zh-TW');if(stepFeatures.has(k))return v.toFixed(3)+' 時間步';return v.toFixed(3);}
// 帳戶明細的上一個／下一個：依目前排序與篩選前後切換。
// 顯示用的中文版本名稱；result.version 本身仍是儲存鍵的一部分，不能改。
function versionLabel(v){return String(v||'').replace('S2 full','S2（不提供金額特徵）· 完整圖與特徵（未做消融）').replace('exploratory snapshot inference','延伸研究模型 · 對完整研究快照推論')}
let navIndex=0;
function markCurrentRow(scroll=false){const open=$('#account-dialog').open&&selected;$$('#result-rows tr').forEach(tr=>{const on=!!open&&tr.querySelector('.idbutton')?.dataset.account===String(selected.nodeid);tr.classList.toggle('current-row',on);if(on){tr.setAttribute('aria-current','true');if(scroll&&!$('#account-dialog').matches(':modal'))tr.scrollIntoView({block:'nearest'})}else tr.removeAttribute('aria-current')})}
function updateAccountNav(){const list=ranked(),i=list.findIndex(r=>r.nodeid===selected.nodeid);if(i>=0)navIndex=i;$('#account-position').textContent=i>=0?`第 ${i+1} / ${list.length} 個`:`已不在目前篩選中（共 ${list.length} 個）`;$('#prev-account').disabled=i>=0?i===0:navIndex<=0;$('#next-account').disabled=i>=0?i===list.length-1:navIndex>=list.length;}
function stepAccount(dir){const list=ranked();if(!list.length)return;const i=list.findIndex(r=>r.nodeid===selected.nodeid);const t=Math.max(0,Math.min(list.length-1,i>=0?i+dir:(dir>0?navIndex:navIndex-1)));selected=list[t];navIndex=t;if(detailView!=='evidence')activeFeature='';page=Math.floor(t/25);renderAccount();renderRows();markCurrentRow(true);$('#account-title').focus?.();rememberAnalysis();}
function showError(message){$('#error').textContent=message;$('#error').hidden=false}
function clearError(){$('#error').hidden=true;$('#error').textContent=''}
// 步驟列可點選：01 隨時可回；02 需已完成檢查；03 需已有分析結果。回到前面的步驟不會清除結果，可再按 03 回來。
function updateStepButtons(){$('#step-upload').disabled=busy;$('#step-validate').disabled=busy||!(lastAudit&&txText);$('#step-result').disabled=busy||!result;}
function step(name){for(const n of ['upload','validate','result']){const b=$('#step-'+n);if(n===name)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current')}updateStepButtons();$('#input-view').hidden=name!=='upload';$('#validation-view').hidden=name!=='validate';$('#results-view').hidden=name!=='result'}
function setBusy(value){busy=value;if($('#step-upload'))updateStepButtons();$('#validate').disabled=value||!ready||!txText;$('#predict').disabled=value||!$('#confirm-snapshot').checked;$('#validate').textContent=value?'正在分析…':'開始分析';$('#predict').textContent=value?'正在建立特徵與執行模型…':'載入固定模型並分析';for(const id of ['transactions','nodes','sample','clear'])$('#'+id).disabled=value}
let browserMode = true;
let activeWorker=null, pendingReject=null, operation=0, requestController=null;
function progress(message){$('#analysis-progress').hidden=false;$('#analysis-progress-text').textContent=message;}
function cancelAnalysis(){operation++;generation++;activeWorker?.terminate();activeWorker=null;pendingReject?.(new DOMException('已取消分析','AbortError'));pendingReject=null;requestController?.abort();setBusy(false);step('upload');$('#analysis-progress').hidden=true;$('#file-summary').textContent='已取消。已選資料仍在，可重新開始分析。';}
$('#cancel-analysis').onclick=cancelAnalysis;
function recoveryNotice(text){$('#recovery-notice').hidden=false;$('#recovery-notice').textContent=text;}
function snapshot(){return {format:1,result,txText,nodeText,sampleSource,splitInfo,lastAudit,page,origin:$('#origin').value,controls:Object.fromEntries(['sort','filter','search','import-budget'].map(id=>[id,$('#'+id).value]))};}
async function rememberAnalysis(){if(!result)return;try{await saveSession(snapshot());}catch{recoveryNotice('本機儲存空間不足或不可用：切頁仍可繼續，重新整理前請先匯出結果。');}}
window.addEventListener('beforeunload',event=>{if(busy){event.preventDefault();event.returnValue='';}});

function deviceRequest(path,payload){
  return new Promise((resolve,reject)=>{
    const worker=new Worker(new URL('./browser-inference.js?v=research-replay1',import.meta.url));
    activeWorker=worker;pendingReject=reject;
    worker.onmessage=({data})=>{if(data.progress){progress(data.progress);return;}worker.terminate();activeWorker=null;pendingReject=null;data.error?reject(Error(data.error)):resolve(data.value)};
    worker.onerror=()=>{worker.terminate();activeWorker=null;pendingReject=null;reject(Error('瀏覽器模型運算失敗。'))};
    worker.postMessage({path,payload});
  });
}
async function api(path,payload){if(browserMode)return deviceRequest(path,payload);requestController=new AbortController();const r=await fetch('/api/'+path,{signal:requestController.signal,method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const type=r.headers.get('content-type')||'';if(!type.includes('application/json'))throw Error('目前是靜態網站，請開啟 8521 的本機推論服務。');const value=await r.json();if(!r.ok)throw Error(value.error||'分析失敗，沒有產生結果。');return value}
function payload(){return {transactions_csv:txText,nodes_csv:nodeText}}
function invalidate(){lastAudit=null;if($('#account-dialog').open)$('#account-dialog').close();caseNotes.clear();reviewMap=null;clearSession().catch(()=>{});$('#origin').value='unknown';generation++;result=null;$('#confirm-snapshot').checked=false;$('#predict').disabled=true;clearError();step('upload');$('#file-summary').textContent=txText?'交易 CSV 已載入，按「開始分析」。':'尚未匯入資料。';setBusy(false)}
async function readFile(id){
 // 換交易檔時，若帳戶清單不是使用者自己選的檔案（例如先前範例資料的 20,000 帳戶），一併清掉，避免沿用到新資料。
 if(id==='transactions'){sampleSource=false;splitInfo=null;$('#mapping').hidden=true;txText='';if(!$('#nodes').files.length)nodeText='';}else{nodeText='';sampleSource=false;splitInfo=null;}
 invalidate();const own=generation;const file=$('#'+id).files[0];if(!file)return;
 if(file.size>7.5*1024*1024){showError('單一檔案最多 7.5 MiB；請縮小檔案後重試。');return;}
 setBusy(true);progress('讀取檔案與配對欄位…');
 try{
   const bytes=await file.arrayBuffer();if(own!==generation)return;
   const text=new TextDecoder('utf-8',{fatal:true}).decode(bytes);
   if(id==='transactions'){
     prepareMapping(text);
     try {
       const metaResponse=await fetch('research-sample.json');
       if(metaResponse.ok){const meta=await metaResponse.json();const digest=await crypto.subtle.digest('SHA-256',bytes);const hash=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('');
         if(hash===meta.sha256){txText=text;const [nodeResponse,splitResponse]=await Promise.all([fetch('research-nodes.csv'),fetch('research-split.json')]);if(nodeResponse.ok&&splitResponse.ok){nodeText=await nodeResponse.text();const split=await splitResponse.json();splitInfo={test:new Set(split.test),validation:new Set(split.validation),positive:new Set(split.test_positive)};sampleSource=true;$('#origin').value='simulation';}}
       }
     }catch{/* Custom uploads remain usable when optional research recognition is unavailable. */}
   }else{nodeText=text;invalidate();}
   $('#file-summary').textContent='已讀取 '+file.name+(sampleSource?'，已核對為完整研究交易並補齊 20,000 帳戶；分析後預設顯示測試組帳戶。':'。可補上帳戶 CSV、檢查欄位。')+(txText?' 按「開始分析」繼續。':' 請先在下方完成欄位配對，再按「開始分析」。');
 }catch(error){showError(error.message+(error.plain?'':' · 請確認檔案為 UTF-8 CSV。'));}
 finally{setBusy(false);$('#analysis-progress').hidden=true;}
}
$('#transactions').onchange=()=>readFile('transactions');$('#nodes').onchange=()=>readFile('nodes');
const loadSample=async()=>{
  const own=++generation;const ownOperation=operation;
  setBusy(true);clearError();progress('載入完整研究交易與帳戶清單…');
  try {
    const responses=await Promise.all(['example-transactions.csv','research-nodes.csv','research-sample.json','research-split.json'].map(path=>fetch(path)));
    if(responses.some(r=>!r.ok))throw Error('研究資料讀取失敗，請重試。');
    const [transactions,accounts,source,split]=await Promise.all([responses[0].text(),responses[1].text(),responses[2].json(),responses[3].json()]);
    const hash=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(transactions));
    const digest=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,'0')).join('');
    if(digest!==source.sha256)throw Error('研究交易檔案與來源紀錄不一致，已停止載入。');
    if(own!==generation)return false;
    $('#mapping').hidden=true;sampleSource=true;txText=transactions;nodeText=accounts;
    splitInfo={test:new Set(split.test),validation:new Set(split.validation),positive:new Set(split.test_positive)};
    $('#transactions').value='';$('#nodes').value='';invalidate();$('#origin').value='simulation';
    $('#file-summary').textContent=`已載入小組 AMLSim 研究資料：${source.transactions.toLocaleString()} 筆交易、${source.accounts.toLocaleString()} 個帳戶。完整研究快照包含訓練組、驗證組及測試組帳戶；本次為固定模型重新推論。`;
    return true;
  }catch(error){if(own===generation)showError(error.message);return false;}
  finally{if(ownOperation===operation){setBusy(false);$('#analysis-progress').hidden=true;}}
};
$('#sample').onclick=async()=>{if(await loadSample())await runAnalysis();};
function reset(){operation++;clearSession().catch(()=>{});$('#recovery-notice').hidden=true;sampleSource=false;splitInfo=null;$('#mapping').replaceChildren();$('#mapping').hidden=true;txText='';nodeText='';result=null;$('#transactions').value='';$('#nodes').value='';$('#search').value='';page=0;invalidate()}
$('#clear').onclick=reset;$('#clear-results').onclick=reset;$('#restart').onclick=reset;$('#back-input').onclick=()=>{step('upload');$('#confirm-snapshot').checked=false;$('#predict').disabled=true;clearError()};
function prepareMapping(text){
  const [headers,...rows]=readCsvRows(text);
  if(headers.length<4){
    // 欄數不足時無法配對四個必要欄位：清掉舊資料並直接說明原因。
    txText='';sampleSource=false;splitInfo=null;$('#mapping').replaceChildren();$('#mapping').hidden=true;invalidate();
    $('#file-summary').textContent='尚未匯入可用的交易 CSV。';
    const error=Error(`這個檔案只有 ${headers.length} 欄；交易 CSV 需要至少 4 欄：轉出帳戶、收款帳戶、金額、時間步。請換一個檔案，或按「下載格式範本」對照。`);error.plain=true;throw error;
  }
  if(new Set(headers).size!==headers.length) throw Error('欄位名稱重複，請先替每一欄設定唯一名稱。');
  const fields=[['sourceNodeId','轉出帳戶','付款人'],['targetNodeId','收款帳戶','收款人'],['value','金額','交易金額'],['time','時間步','交易時間步']];
  // Common header names for each field (compared after lower-casing and turning spaces/hyphens into _).
  const aliases=[
    ['sourcenodeid','source_node_id','source','sender','from','payer','轉出帳戶','付款人','來源帳戶','來源'],
    ['targetnodeid','target_node_id','target','receiver','to','payee','收款帳戶','收款人','去向帳戶','目的帳戶'],
    ['value','amount','transaction_amount','amt','金額','交易金額','交易額'],
    ['time','step','timestep','time_step','transaction_time_step','時間步','交易時間步'],
  ];
  const normalizeHeader=value=>value.trim().toLowerCase().replace(/[\s-]+/g,'_');
  const panel=$('#mapping');panel.replaceChildren();panel.hidden=false;
  const title=document.createElement('h3');title.textContent='配對交易欄位';panel.append(title);
  const hint=document.createElement('p');hint.textContent='下拉選單列的是 CSV 欄名。常見欄名（例如 sender、amount、付款人）會自動配對，其他欄名請手動選。';panel.append(hint);
  const controls=fields.map(([key,label],fieldIndex)=>{
    const wrapper=document.createElement('label');wrapper.textContent=label;
    const select=document.createElement('select');select.add(new Option('選擇來源欄位',''));
    headers.forEach((name,i)=>select.add(new Option(name,String(i))));
    const match=headers.findIndex(name=>aliases[fieldIndex].includes(normalizeHeader(name)));
    select.value=match<0?'':String(match);wrapper.append(select);panel.append(wrapper);return select;
  });
  const preview=document.createElement('div');preview.className='tablewrap';panel.append(preview);
  function apply(){
    sampleSource=false;splitInfo=null;
    const indexes=controls.map(c=>c.value);
    txText='';
    if(indexes.includes('')||new Set(indexes).size<4){preview.textContent='請為四個欄位各選一個不同來源。';invalidate();return;}
    const mapped=rows.map(row=>indexes.map(i=>row[i]??''));
    const bad=rows.findIndex(row=>row.length!==headers.length);
    if(bad>=0){invalidate();showError('第 '+(bad+2)+' 列欄位數與標題不符，請檢查逗號與引號後重新匯入。');return;}
    const quote=v=>'"'+v.replaceAll('"','""')+'"';
    txText=[fields.map(f=>f[0]).join(','),...mapped.map(row=>row.map(quote).join(','))].join('\n');
    preview.innerHTML='<table><caption>前五列預覽</caption><thead><tr>'+fields.map(f=>'<th>'+f[1]+'</th>').join('')+'</tr></thead><tbody>'+mapped.slice(0,5).map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';invalidate();
  }
  controls.forEach(c=>c.onchange=apply);apply();
}
function fitMessage() {
  const source = $('#origin').value;
  const notes = [source === 'simulation'
    ? '你選的是同類模擬資料。相同來源仍可能出現不同的交易模式。'
    : '這份資料與訓練資料的可比性尚未確認。模型只在模擬帳戶上訓練，排序僅供探索。'];
  if (lastAudit && (lastAudit.max_step > 149 || lastAudit.min_step < 1))
    notes.push('時間值超出訓練資料的 1–149 步。請核對單位；秒、分鐘和模擬步長會產生不同的交易間隔。');
  if (!nodeText.trim()) notes.push('只列出有交易的帳戶，未出現的帳戶不在排序中。');
  notes.push(sampleSource ? '這是小組完整研究快照，包含訓練組、驗證組與測試組帳戶。本頁只輸入交易與帳戶編號；測試組有標記的評估結果請到「模型準確度」頁依研究版本核對。' : '可以依模型分數排序帳戶、檢視交易往來。本頁未輸入帳戶標記，不計算準確率。');
  if(lastAudit && lastAudit.accounts<=2) notes.push('往來對象很少，請核對是否只匯出單一帳戶的片段。');
  return notes.join(' ');
}
function updateFit() {
  $('#fit').textContent = fitMessage();
  $('#confirm-snapshot').checked = false;
  $('#predict').disabled = true;
}
$('#origin').onchange = updateFit;
$('#jump-list').onclick = () => { $('#result-rows .idbutton')?.focus({ preventScroll: true }); $('.results-table').scrollIntoView({ block: 'start' }); };
$('#show-alerts').onclick = () => {
  $('#filter').value = 'either';
  $('#search').value = '';
  page = 0;
  renderRows();
  rememberAnalysis();
  $('#result-rows button')?.focus();
};
function alertCount() {
  return result.rows.filter(row => row.xgboost_pred || row.graphsage_pred).length;
}
function sourceName(){return sampleSource?'小組 AMLSim 完整研究資料':'本次匯入資料';}
$('#import-budget').onchange=()=>{page=0;renderRows();rememberAnalysis();};
function splitCells(id){const sp=splitOf(id);const label=sp==='test'?(splitInfo.positive.has(id)?'<b class="label-pos">有標記</b>':'未標記'):'<span class="muted" title="非測試組帳戶不顯示標記">—</span>';return `<td class="col-split"><span class="split-tag split-${sp}">${splitName[sp]}</span></td><td>${label}</td>`}
function testSummary(){
  const rows=result.rows.filter(r=>splitOf(r.nodeid)==='test');
  const pos=rows.filter(r=>splitInfo.positive.has(r.nodeid)).length;
  const part=m=>{const tp=rows.filter(r=>r[m+'_pred']&&splitInfo.positive.has(r.nodeid)).length,fp=rows.filter(r=>r[m+'_pred']&&!splitInfo.positive.has(r.nodeid)).length;return `找到 ${tp} / ${pos}、誤報 ${fp}`};
  const others=result.rows.length-rows.length;
  return `<details><summary>測試組標記與兩個模型的核對結果</summary><h3>測試組帳戶的評估結果</h3><p>測試帳戶 ${rows.length.toLocaleString()} 個，其中 ${pos} 個有標記。GraphSAGE：${part('graphsage')}；XGBoost：${part('xgboost')}。</p><p class="sourcesline">其餘 ${others.toLocaleString()} 個是訓練組或驗證組帳戶，模型在訓練、選參時已看過，分數偏高是預期現象，不能當成效能證據。切分依 seed 0，<a href="research-split.json" download>下載切分紀錄</a>。</p></details>`;
}
function presentFinding() {
  $('#result-source').textContent=sourceName();if($('#account-dialog').open)$('#account-dialog').close();
  const scope = scopeRows(), count = scope.filter(r => level(r) > 0).length, high = scope.filter(r => level(r) === 2).length;
  $('#finding').textContent = count ? (high ? `先查 ${high} 個高優先帳戶` : `先查 ${count} 個中優先帳戶`) + (high && count > high ? `，再看 ${count - high} 個中優先帳戶` : '') : '兩個模型都沒有發出提示';
  $('#next-action').textContent = count
    ? '點「特徵與交易」核對交易，再決定是否追查。'
    : '仍可能有漏掉的帳戶。可從排序前面的帳戶查看往來，並核對原始紀錄。';
  $('#sort').value = 'priority';
  $('#filter').value = splitInfo ? 'test' : 'all';
  $('#filter-test').hidden = !splitInfo;
  $$('.split-col').forEach(th => th.hidden = !splitInfo);
  $('#test-summary').hidden = !splitInfo;
  if (splitInfo) $('#test-summary').innerHTML = testSummary();
  $('#show-alerts').hidden = count === 0;
  const a = lastAudit;
  $('#result-fit').textContent = (a ? `已自動檢查：${a.accounts.toLocaleString()} 個帳戶、${a.transactions.toLocaleString()} 筆交易、時間步 ${a.min_step}–${a.max_step}。` + (a.warnings.length ? '注意：' + a.warnings.map(w => w.replace(/[。.]$/, '')).join('；') + '。' : '') : '') + fitMessage();
}
function renderAudit(a){$('#audit').innerHTML=`<div class="stats"><div class="stat"><span>帳戶</span><strong>${a.accounts.toLocaleString()}</strong></div><div class="stat"><span>交易</span><strong>${a.transactions.toLocaleString()}</strong></div><div class="stat"><span>交易時間步</span><strong>${a.min_step}–${a.max_step}</strong></div></div><ul class="auditlist">${a.warnings.map(w=>`<li>${esc(w)}</li>`).join('')}</ul><details><summary>核對檔案指紋</summary><code>${a.input_sha256}</code></details>`}
const validateData=async()=>{const own=operation;clearError();setBusy(true);try{const data=await api('validate',payload());if(own!==operation)return;const a=data.audit;lastAudit=a;updateFit();renderAudit(a);$('#confirm-snapshot').checked=false;step('validate')}catch(e){if(e.name!=='AbortError'&&own===operation)showError(e.message);}finally{if(own===operation){setBusy(false);$('#analysis-progress').hidden=true;}}};
$('#confirm-snapshot').onchange=()=>$('#predict').disabled=busy||!$('#confirm-snapshot').checked;
for(const b of document.querySelectorAll('.steps [data-step]'))b.onclick=()=>{if(b.disabled)return;clearError();step(b.dataset.step);if(b.dataset.step==='validate')$('#predict').disabled=busy||!$('#confirm-snapshot').checked;$('.steps').scrollIntoView({block:'nearest'});};
$('#predict').onclick=async()=>{if(!$('#confirm-snapshot').checked||busy)return;const own=operation;clearError();setBusy(true);progress('2 / 3 計算帳戶特徵並執行兩個模型…');try{const value=await api('predict',payload());if(own!==operation)return;result=value;page=0;presentFinding();$('#model-version').textContent=versionLabel(result.version);updateResultStats();renderRows();step('result');await rememberAnalysis();}catch(e){if(e.name!=='AbortError'&&own===operation)showError(e.message);}finally{if(own===operation){setBusy(false);$('#analysis-progress').hidden=true;}}};
function updateResultStats(){$('#result-stats').innerHTML=[[splitInfo?'測試組帳戶':'本次分析帳戶',scopeRows().length],['高優先：兩個模型都提示',scopeRows().filter(r=>level(r)===2).length],['中優先：一個模型提示',scopeRows().filter(r=>level(r)===1).length]].map(([label,v])=>`<div class="stat"><span>${label}</span><strong>${v.toLocaleString()}</strong></div>`).join('');}
async function runAnalysis(){if(busy||!ready||!txText)return false;const own=++operation;progress('1 / 3 檢查 CSV、帳戶清單與觀測範圍…');await validateData();if(own!==operation||$('#validation-view').hidden)return false;if(!sampleSource){$('#analysis-progress').hidden=true;return false;}$('#confirm-snapshot').checked=true;await $('#predict').onclick();return !$('#results-view').hidden}
$('#validate').onclick=runAnalysis;
function scopeRows(){return splitInfo?result.rows.filter(r=>splitOf(r.nodeid)==='test'):result.rows}
function level(r){return (r.xgboost_pred?1:0)+(r.graphsage_pred?1:0)}
// Within a priority level, order by the mean of each model's rank (1 = highest score).
// Ranks keep both models equally weighted even though their score scales differ.
const rankCache=new WeakMap();
function rankAvg(r){let ranks=rankCache.get(result);if(!ranks){ranks=new Map();for(const m of ['xgboost','graphsage']){const sorted=[...result.rows].sort((a,b)=>b[m+'_score']-a[m+'_score']);let rank=0,prev=null;sorted.forEach((row,i)=>{if(row[m+'_score']!==prev){rank=i+1;prev=row[m+'_score']}ranks.set(row.nodeid,(ranks.get(row.nodeid)||0)+rank/2)})}rankCache.set(result,ranks)}return ranks.get(r.nodeid)}
function ranked(){if(!result)return[];let model=$('#sort').value,filter=$('#filter').value,search=$('#search').value.trim(),review=$('#review-filter').value;return result.rows.filter(r=>(!search||String(r.nodeid)===search)&&(!review||reviewStatus(r.nodeid)===review)&&(filter==='all'||!splitInfo||filter==='test'||splitOf(r.nodeid)==='test')&&(filter==='all'||filter==='test'&&splitOf(r.nodeid)==='test'||filter==='either'&&(r.xgboost_pred||r.graphsage_pred)||filter==='alert'&&level(r)===2||filter==='disagree'&&r.xgboost_pred!==r.graphsage_pred)).sort((a,b)=>model==='priority'?(level(b)-level(a)||rankAvg(a)-rankAvg(b)||a.nodeid-b.nodeid):(b[model+'_score']-a[model+'_score']||a.nodeid-b.nodeid)).slice(0,Number($('#import-budget').value)||Infinity)}
function renderRows(){let rows=ranked();$('#visible-scope').textContent=splitInfo?($('#filter').value==='all'?'目前顯示完整研究快照（含訓練組、驗證組與測試組帳戶）。':'目前僅顯示測試組帳戶；切換「全部」可查看完整快照。'):'目前顯示匯入檔案的帳戶；未提供帳戶 CSV 時，只包含交易端點。';
  const first = rows[0];
  const inspect = $('#first-account');
  inspect.hidden = !first;
  $('#jump-list').hidden = !first;
  if (first) {
    inspect.textContent = '查看目前排名第一的帳戶 #' + first.nodeid + ' 的交易';
    inspect.onclick = () => openAccount(first.nodeid, 'relations');
  }
  let pages=Math.max(1,Math.ceil(rows.length/25));page=Math.min(page,pages-1);$('#result-rows').innerHTML=rows.slice(page*25,(page+1)*25).map((r,i)=>`<tr><td>${page*25+i+1}</td><td><button class="idbutton" data-account="${r.nodeid}" aria-label="打開帳戶 #${r.nodeid} 的特徵與交易">#${r.nodeid}</button></td><td>${fmtScore(r.xgboost_score)}</td><td>${fmtScore(r.graphsage_score)}</td><td class="col-prio"><span class="prio prio-${['low','mid','high'][level(r)]}">${['低','中','高'][level(r)]}</span><small class="prio-why">XGBoost ${r.xgboost_pred?'提示':'未提示'}・GraphSAGE ${r.graphsage_pred?'提示':'未提示'}</small></td>${splitInfo?splitCells(r.nodeid):''}<td><span class="review-badge review-${['待查','已查看','需補資料'].indexOf(reviewStatus(r.nodeid))}">${reviewStatus(r.nodeid)}</span></td><td class="col-explore"><button class="rowbutton" data-account="${r.nodeid}">特徵與交易</button></td></tr>`).join('')||'<tr><td colspan="'+(splitInfo?9:7)+'">沒有符合條件的帳戶，請修改查詢或篩選。</td></tr>';$('#page-label').textContent=`${page+1} / ${pages} 頁 · ${rows.length} 個帳戶`;$('#prev').disabled=page===0;$('#next').disabled=page+1===pages;$$('[data-account]').forEach(b=>b.onclick=()=>openAccount(Number(b.dataset.account)));markCurrentRow()}
for(const id of ['sort','filter','search','review-filter'])$('#'+id).addEventListener(id==='search'?'input':'change',()=>{page=0;renderRows();rememberAnalysis();});$('#prev').onclick=()=>{page--;renderRows();rememberAnalysis()};$('#next').onclick=()=>{page++;renderRows();rememberAnalysis()};
function openAccount(id, view='reason'){activeFeature='';selected=result.rows.find(r=>r.nodeid===id);detailView=view;renderAccount();const d=$('#account-dialog');
if(matchMedia('(min-width:1000px)').matches){const results=$('#results-view');results.append(d);results.classList.add('with-case');if(!d.open)d.show();markCurrentRow();d.querySelector('h2').scrollIntoView({block:'nearest'});return;}
scrollLock={y:scrollY};document.documentElement.classList.add('modal-open');Object.assign(document.body.style,{position:'fixed',top:`-${scrollLock.y}px`,left:'0',right:'0'});d.showModal()}
function renderAccount(){const r=selected;$('#account-title').textContent='帳戶 #'+r.nodeid+' · '+sourceName();updateAccountNav();$$('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===(detailView==='evidence'?'reason':detailView))));if(detailView==='evidence'&&!activeFeature)detailView='reason';const scores=`<div class="scorepair"><div><small>XGBoost / 門檻 ${result.thresholds.xgboost.toFixed(5)}</small><strong>${fmtScore(r.xgboost_score)}</strong></div><div><small>GraphSAGE / 門檻 ${result.thresholds.graphsage.toFixed(5)}</small><strong>${fmtScore(r.graphsage_score)}</strong></div></div>`;if(detailView==='report'){renderReport(r);return}if(detailView==='evidence'){renderEvidence(r);return}if(detailView==='reason' && !r.shap){$('#account-body').innerHTML=scores+'<p class="notice">'+(level(r)===2?'兩個模型的分數都達到門檻，因此列為高優先。':level(r)===1?'一個模型達到門檻，因此列為中優先。':'兩個模型都未達門檻；仍可能漏掉。')+' 模型分數不是犯罪機率。下列是實際輸入特徵，不代表每項都讓分數上升，也不等同因果解釋。</p><h3>本次評分使用的帳戶特徵</h3><p class="sourcesline">中位數＝本次 '+result.rows.length.toLocaleString('zh-TW')+' 個帳戶的中間值；高於中位數不代表可疑。</p>'+featureTable(r)+evidenceBar(r);return}if(detailView==='reason'){const entries=Object.entries(r.shap).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));$('#account-body').innerHTML=scores+'<h3>XGBoost 的逐特徵貢獻</h3><p class="sourcesline">正值推向「有標記」，負值推向「未標記」。這是 raw margin 的 TreeSHAP，不是機率百分點；GraphSAGE 分數不以這份 SHAP 解釋。</p>'+entries.map(([k,v])=>`<div class="reasonrow ${v<0?'negative':''}"><span>${names[k]||k}</span><span>輸入 ${fmtFeature(k,r.features[k])} ${medianNote(k)}</span><b>${v>=0?'+':''}${v.toFixed(4)}</b></div>`).join('')+`<p class="margin-summary">基底 margin ${r.base_margin.toFixed(5)} ＋ 貢獻總和 ${(r.raw_margin-r.base_margin).toFixed(5)} ＝ raw margin ${r.raw_margin.toFixed(5)}。sigmoid 後為 ${fmtScore(r.xgboost_score)}。每次推論都會檢查加總一致性。</p>`}else{const edges=result.edges.filter(e=>e.sourceNodeId===r.nodeid||e.targetNodeId===r.nodeid);const incoming=edges.filter(e=>e.targetNodeId===r.nodeid).reduce((s,e)=>s+e.transaction_count,0),outgoing=edges.filter(e=>e.sourceNodeId===r.nodeid).reduce((s,e)=>s+e.transaction_count,0);$('#account-body').innerHTML=scores+`<p class="relationlist">流入 ${incoming} 筆 ↘　<b>#${r.nodeid}</b>　↗ 流出 ${outgoing} 筆</p><p class="sourcesline">以下為本次匯入資料的實際聚合關係，不是封存案例。自轉交易同時計入流入與流出。</p><div class="tablewrap"><table><thead><tr><th>來源</th><th>去向</th><th>交易筆數</th><th>金額合計</th></tr></thead><tbody>${edges.map(e=>`<tr><td>#${e.sourceNodeId}</td><td>#${e.targetNodeId}</td><td>${e.transaction_count}</td><td>${e.amount_sum.toFixed(2)}</td></tr>`).join('')||'<tr><td colspan="4">此帳戶沒有交易。</td></tr>'}</tbody></table></div>`;renderImportedNetwork(r.nodeid,edges)}}
$$('[data-view]').forEach(b=>b.onclick=()=>{detailView=b.dataset.view;renderAccount()});$('#close-account').onclick=()=>$('#account-dialog').close();$('#prev-account').onclick=()=>stepAccount(-1);$('#next-account').onclick=()=>stepAccount(1);$('#account-dialog').addEventListener('close',()=>{renderRows();$('#results-view').classList.remove('with-case');document.documentElement.classList.remove('modal-open');Object.assign(document.body.style,{position:'',top:'',left:'',right:''});if(scrollLock)window.scrollTo(0,scrollLock.y);scrollLock=null});
function download(text,type,name){const u=URL.createObjectURL(new Blob([text],{type})),a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),3000)}
function csv(rows){return '\uFEFF'+rows.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\n')}
$('#template').onclick=()=>download('sourceNodeId,targetNodeId,value,time\n216,14730,163.3,1\n322,5431,143.11,1\n','text/csv','transactions-template.csv');
$('#export').onclick=()=>{if(!result)return;const cols=['nodeid','priority','xgboost_score','graphsage_score','xgboost_pred','graphsage_pred',...(splitInfo?['split_seed0','test_label']:[]),'review_status'];const value=(r,c)=>c==='review_status'?reviewStatus(r.nodeid):c==='priority'?['低','中','高'][level(r)]:c==='split_seed0'?splitOf(r.nodeid):c==='test_label'?(splitOf(r.nodeid)==='test'?Number(splitInfo.positive.has(r.nodeid)):''):r[c];download(csv([cols,...ranked().map(r=>cols.map(c=>value(r,c)))]),'text/csv;charset=utf-8','snapshot-risk-ranking.csv')};
$('#export-receipt').onclick=()=>{if(!result)return;download(JSON.stringify({created_at:new Date().toISOString(),source_declaration:$('#origin').value,applicability:fitMessage(),alert_accounts:alertCount(),version:result.version,model_hashes:result.model_hashes,thresholds:result.thresholds,audit:result.audit,sort:$('#sort').value,filter:$('#filter').value,search:$('#search').value,scope:'exploratory inference; no evaluation labels used'},null,2),'application/json','snapshot-analysis-receipt.json')};
(async()=>{
  if (['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) {
    try {
      const response = await fetch('/api/health', {signal: AbortSignal.timeout(2000), cache: 'no-store'});
      if (response.ok && response.headers.get('content-type')?.includes('application/json')) {
        const health = await response.json();
        if (health.ready === true && health.thresholds && health.version) {
          browserMode = false;
        }
      }
    } catch {
      // Static previews use the bundled models when the optional Python service is unavailable.
    }
  }
  ready = true;
  setBusy(false);
 try {
   const saved=await restoreSession();
   if(saved?.format===1&&saved.result?.rows){
     ({result,txText,nodeText,sampleSource,splitInfo,lastAudit}=saved);
     $('#origin').value=saved.origin||'unknown';if(lastAudit){renderAudit(lastAudit);updateFit();$('#confirm-snapshot').checked=true;}presentFinding();
     for(const [id,value] of Object.entries(saved.controls||{}))if($('#'+id))$('#'+id).value=value;
     page=saved.page||0;$('#model-version').textContent=versionLabel(result.version);updateResultStats();renderRows();step('result');
     recoveryNotice('已恢復本分頁的分析與篩選。資料僅保存在此裝置，24 小時後到期；「清除本次資料」會立即移除。');
     const url=new URL(location.href);url.searchParams.delete('demo');history.replaceState(null,'',url);return;
   }
 }catch{recoveryNotice('此瀏覽器無法恢復分析；請重新載入資料。');}
 if (ready && new URLSearchParams(location.search).get('demo') === '1') {
   const loaded = await loadSample();
   if (!loaded) return;
   await runAnalysis();
   const url = new URL(location.href);
   url.searchParams.delete('demo');
   history.replaceState(null, '', url);
 }
})();

function renderImportedNetwork(account, edges) {
  const body = $('#account-body');
  const panel = document.createElement('section');
  panel.className = 'panel';
  const heading = document.createElement('h3');
  heading.textContent = '交易方向與逐筆明細';
  const neighbors = [...new Set(edges.flatMap(edge => [edge.sourceNodeId, edge.targetNodeId]))]
    .filter(id => id !== account);
  const direction = document.createElement('select');
  direction.setAttribute('aria-label', '交易方向');
  for (const [label, value] of [['所有方向','all'],['流入','in'],['流出','out']]) {
    direction.add(new Option(label, value));
  }
  const counterparty = document.createElement('select');
  counterparty.setAttribute('aria-label', '交易對手');
  counterparty.add(new Option('所有交易對手','all'));
  for (const id of neighbors) counterparty.add(new Option('#'+id,id));
  const controls = document.createElement('div');
  controls.className = 'controls';
  controls.append(direction,counterparty);
  const graph = document.createElement('div');
  graph.className = 'imported-flow';
  graph.setAttribute('aria-label','一階交易關係');
  const details = document.createElement('div');
  details.className = 'tablewrap';
  let offset = 0;
  const events = (result.transactions || []).filter(([from,to]) => from === account || to === account);
  // 雙向往來：同一帳戶既轉入也收過本帳戶的錢（不含自己轉給自己）。
  const senders = new Set(events.filter(([,to]) => to === account).map(([from]) => from));
  const twoWay = new Set(events.filter(([from,to]) => from === account && to !== account && senders.has(to)).map(([,to]) => to));
  function update() {
    const target = counterparty.value === 'all' ? null : Number(counterparty.value);
    const filtered = events.filter(([from,to]) =>
      (target === null || from === target || to === target) &&
      (direction.value === 'all' || (direction.value === 'in' ? to === account : from === account)));
    // 依交易筆數排序（同筆數依帳戶 ID），每個帳戶標出筆數。
    const tally = list => {const counts=new Map();for(const id of list)counts.set(id,(counts.get(id)||0)+1);return [...counts].sort((a,b)=>b[1]-a[1]||a[0]-b[0]);};
    const incoming = tally(filtered.filter(([,to])=>to===account).map(([from])=>from));
    const outgoing = tally(filtered.filter(([from])=>from===account).map(([,to])=>to));
    // 流入、流出各一列：列標題寫方向，帳戶按鈕橫向排列、放不下自動換行。
    const row = (ids,label) => {
      const group=document.createElement('div');
      group.className='flow-row';
      const caption=document.createElement('strong');
      caption.textContent=label+' · '+ids.length+' 個帳戶';
      const chips=document.createElement('div');
      chips.className='flow-chips';
      for(const [id,n] of ids.slice(0,8)){
        const button=document.createElement('button');
        button.className='outline';
        button.textContent=(twoWay.has(id)?'⇄ ':'')+'#'+id+' '+n+' 筆';
        button.onclick=()=>{counterparty.value=id===account?'all':String(id);offset=0;update();};
        chips.append(button);
      }
      if(ids.length>8){const more=document.createElement('small');more.textContent='還有 '+(ids.length-8)+' 個';chips.append(more);}
      group.append(caption,chips);
      return group;
    };
    graph.replaceChildren(...[[incoming,'流入 → #'+account],[outgoing,'#'+account+' → 流出']].filter(([ids])=>ids.length).map(([ids,label])=>row(ids,label)));
    details.innerHTML='<table><thead><tr><th>時間步</th><th>來源</th><th>去向</th><th>金額</th></tr></thead><tbody>'+
      filtered.slice(offset,offset+25).map(([from,to,value,time])=>
        '<tr><td>'+time+'</td><td>#'+from+'</td><td>#'+to+'</td><td>'+value.toLocaleString('zh-TW')+'</td></tr>').join('')+
      '</tbody></table>';
    const count=document.createElement('p'); count.textContent=filtered.length ? '第 '+(offset+1)+'–'+Math.min(offset+25,filtered.length)+' 筆，共 '+filtered.length+' 筆' : '沒有符合的交易。';
    details.append(count);
    for(const [label,delta] of [['上一頁',-25],['下一頁',25]]){
      const button=document.createElement('button');button.className='outline';button.textContent=label;
      button.disabled=offset+delta<0||offset+delta>=filtered.length;button.onclick=()=>{offset+=delta;update();};details.append(button);
    }
  }
  direction.onchange=counterparty.onchange=()=>{offset=0;update();};
  const hint = document.createElement('p');
  hint.className = 'flow-hint';
  hint.textContent = '⇄ 雙向往來 · 點帳戶只看與它之間的交易';
  panel.append(heading,controls,graph,hint,details);
  body.querySelector('.scorepair').after(panel);
  update();
}

// 特徵表：依「交易次數、時間、往來對象」分組，本帳戶與全體中位數並排。
const featureGroups=[['交易次數',['in_tx_count','out_tx_count']],['時間',['active_step_count','mean_interarrival_steps','median_interarrival_steps']],['往來對象',['in_degree','out_degree','neighbor_count','local_density','two_hop_neighbor_count']]];
function plainFeature(k,v){return intFeatures.has(k)&&Number.isInteger(v)?v.toLocaleString('zh-TW'):v.toFixed(3);}
function medianText(k){const m=featureMedian(k);if(m==null)return '—';return intFeatures.has(k)?(Number.isInteger(m)?m.toLocaleString('zh-TW'):m.toFixed(1)):m.toFixed(3);}
function featureTable(r){
  const label=k=>esc(names[k]||k)+(stepFeatures.has(k)?'（時間步）':'');
  return '<div class="tablewrap"><table class="feature-table"><thead><tr><th>特徵</th><th>本帳戶</th><th>全體中位數</th></tr></thead><tbody>'+
    featureGroups.map(([group,keys])=>'<tr class="feature-group"><th colspan="3">'+group+'</th></tr>'+
      keys.filter(k=>k in r.features).map(k=>'<tr><td>'+label(k)+'</td><td>'+plainFeature(k,r.features[k])+'</td><td>'+medianText(k)+'</td></tr>').join('')).join('')+
    '</tbody></table></div>';
}
// 特徵相關的交易只有四種不同範圍；按鈕上直接標出筆數。
function evidenceRecords(id,f){
  const tx=result.transactions, direct=tx.filter(([a,b])=>a===id||b===id);
  const neighbors=new Set(direct.flatMap(([a,b])=>[a,b]).filter(n=>n!==id));
  if(f.startsWith('in_')) return [direct.filter(t=>t[1]===id),'此帳戶所有流入'];
  if(f.startsWith('out_')) return [direct.filter(t=>t[0]===id),'此帳戶所有流出'];
  if(f==='local_density') return [tx.filter(([a,b])=>neighbors.has(a)&&neighbors.has(b)),'一階鄰居彼此間的交易'];
  if(f==='two_hop_neighbor_count') return [tx.filter(([a,b])=>(neighbors.has(a)&&b!==id&&!neighbors.has(b))||(neighbors.has(b)&&a!==id&&!neighbors.has(a))),'一階鄰居與外圍帳戶間的交易'];
  return [direct,'此帳戶所有流入與流出'];
}
function evidenceBar(r){
  const counted=Array.isArray(result.transactions);
  const button=(f,label)=>'<button class="outline" data-evidence="'+f+'">'+label+(counted?' '+evidenceRecords(r.nodeid,f)[0].length.toLocaleString('zh-TW')+' 筆':'')+'</button>';
  return '<div class="evidence-links"><span>查看交易：</span>'+button('in_tx_count','流入')+button('out_tx_count','流出')+button('local_density','鄰居之間')+button('two_hop_neighbor_count','鄰居與外圍')+'</div>';
}
$('#account-body').addEventListener('click', event=>{
  const button=event.target.closest('[data-evidence]');
  if (!button) return;
  activeFeature=button.dataset.evidence;
  detailView='evidence';
  renderAccount();
  $('#evidence-heading').focus();
});
function draftKey(id){return 'aml-case/'+result.audit.input_sha256+'/'+result.version+'/'+id;}
let reviewMap=null;
function reviewStatus(id){if(!result)return '待查';if(!reviewMap){reviewMap=new Map();const prefix='aml-case/'+result.audit.input_sha256+'/'+result.version+'/';try{for(const key of Object.keys(localStorage))if(key.startsWith(prefix)){const d=JSON.parse(localStorage.getItem(key));if(d?.status)reviewMap.set(Number(key.slice(prefix.length)),d.status);}}catch{}}return reviewMap.get(Number(id))||'待查';}
function persistDraft(id){const draft=caseNote(id);draft.source=sourceName();draft.updated=new Date().toISOString();reviewMap=null;try{localStorage.setItem(draftKey(id),JSON.stringify(draft));}catch{showError('本機空間不足，請下載報告保存。');}}
function caseNote(id) {
  if(!caseNotes.has(id)){
    let saved;try{saved=JSON.parse(localStorage.getItem(draftKey(id)));}catch{}
    caseNotes.set(id,saved||{note:'',status:'待查',evidence:''});
  }
  return caseNotes.get(id);
}
function renderEvidence(row) {
  const id=row.nodeid, f=activeFeature, tx=result.transactions;
  const body=$('#account-body');
  body.innerHTML='<h3 id="evidence-heading" tabindex="-1"></h3><p id="scope"></p><div class="tablewrap"></div><div class="pager"></div>';
  $('#evidence-heading').textContent=(names[f]||f)+' · '+fmtFeature(f,row.features[f]);
  if(!Array.isArray(tx)){ $('#scope').textContent='本次服務僅提供彙總資料，可在交易往來查看帳戶關係。'; return; }
  let [records,scope]=evidenceRecords(id,f);
  $('#scope').textContent=`時間步 ${result.audit.min_step}–${result.audit.max_step} · ${scope} · ${records.length} 筆。特徵由整段觀測資料計算。`;
  let offset=0;
  const allRecords=records, counts=new Map();
  for(const tx of records) counts.set(tx[3],(counts.get(tx[3])||0)+1);
  const selector=document.createElement('select');selector.setAttribute('aria-label','證據時間步');selector.add(new Option('整段觀測期間',''));
  const bars=document.createElement('div');bars.className='evidence-bars';bars.setAttribute('aria-label','每個有交易的時間步與筆數');
  const steps=[...counts.keys()].sort((a,b)=>a-b), ranges=[];
  const size=Math.max(1,Math.ceil(steps.length/60));
  for(let i=0;i<steps.length;i+=size){
    const group=steps.slice(i,i+size),lo=group[0],hi=group.at(-1);
    ranges.push({lo,hi,n:group.reduce((total,t)=>total+counts.get(t),0)});
  }
  const max=Math.max(1,...ranges.map(r=>r.n));
  for(const [index,{lo,hi,n}] of ranges.entries()){
    const label='時間步 '+lo+(lo===hi?'':'–'+hi)+' · '+n+' 筆';
    selector.add(new Option(label,String(index)));
    const bar=document.createElement('button');bar.title=label;bar.setAttribute('aria-label',label);bar.dataset.step=index;bar.style.height=(12+48*n/max)+'px';bar.onclick=()=>{selector.value=String(index);selector.onchange();};bars.append(bar);
  }
  selector.onchange=()=>{offset=0;const range=ranges[selector.value];records=range?allRecords.filter(tx=>tx[3]>=range.lo&&tx[3]<=range.hi):allRecords;for(const b of bars.children)b.setAttribute('aria-pressed',String(b.dataset.step===selector.value));render();};
  $('#scope').after(selector,bars);
  const render=()=>{
    const area=body.querySelector('.tablewrap');
    area.innerHTML='<table><thead><tr><th>時間步</th><th>轉出 → 收款</th><th>金額</th><th>證據</th></tr></thead><tbody></tbody></table>';
    for(const [a,b,v,t] of records.slice(offset,offset+12)){
      const tr=area.querySelector('tbody').insertRow();
      for(const val of [t,'#'+a+' → #'+b,v]) tr.insertCell().textContent=val;
      const btn=document.createElement('button');btn.textContent='引用至報告';btn.className='outline';
      btn.onclick=()=>{caseNote(id).evidence=`${names[f]||f} · ${scope}（${selector.selectedOptions[0].textContent}，共 ${records.length} 筆）\n時間步 ${t}：#${a} → #${b}，金額 ${v}`;persistDraft(id);detailView='report';renderAccount();};
      tr.insertCell().append(btn);
    }
    const pager=body.querySelector('.pager');pager.replaceChildren();
    if(!records.length){pager.textContent='此範圍沒有交易。';return;}
    for(const [title,delta] of [['上一頁',-12],['下一頁',12]]){
      const b=document.createElement('button');b.textContent=title;b.disabled=offset+delta<0||offset+delta>=records.length;b.onclick=()=>{offset+=delta;render();};pager.append(b);
    }
  };render();
}
function renderReport(row){
  const draft=caseNote(row.nodeid),body=$('#account-body');
  body.innerHTML='<h3>帳戶查核報告</h3><p id="citation"></p><label>查核狀態<select id="case-state"><option>待查</option><option>已查看</option><option>需補資料</option></select></label><label>人工備註<textarea id="case-note" rows="3" maxlength="500"></textarea></label><button class="primary" id="case-download">下載一頁報告</button><p>下載後可列印或另存 PDF。草稿保存在此瀏覽器，重載相同資料與模型即可繼續。</p>';
  $('#citation').textContent=draft.evidence||'尚未引用交易。可從帳戶特徵選取一筆交易。';
  $('#case-state').value=draft.status;$('#case-state').onchange=e=>{draft.status=e.target.value;persistDraft(row.nodeid);};
  $('#case-note').value=draft.note;$('#case-note').oninput=e=>{draft.note=e.target.value;persistDraft(row.nodeid);};
  $('#case-download').onclick=()=>exportReport(row.nodeid,[
    ['資料來源',sampleSource?'小組 AMLSim 研究交易（完整快照）':'使用者匯入交易'],['模型版本',versionLabel(result.version)],
    ['觀測範圍',`時間步 ${result.audit.min_step}–${result.audit.max_step}，${result.audit.transactions} 筆交易`],
    ...['xgboost','graphsage'].map(m=>[m,`模型分數 ${fmtScore(row[m+'_score'])}／門檻 ${result.thresholds[m].toFixed(5)}／${row[m+'_pred']?'提示':'未提示'}`]),
    ['查核狀態',draft.status]],draft.evidence,draft.note,'本次資料未提供真實標記。模型分數僅供安排查核順序，單筆交易不能證明洗錢。');
}
