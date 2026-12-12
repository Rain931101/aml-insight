importScripts('./csv.js');
// Model evaluation runs in a dedicated worker; imported records stay on the device.
const required = ['sourceNodeId','targetNodeId','value','time'];
const sigmoid = x => 1 / (1 + Math.exp(-x));
function parse(text, fields) {
  const rows=readCsvRows(text);
  const headers = rows.shift();
  if (new Set(headers).size !== headers.length || headers.some(h=>h.trim()!==h)) throw Error('請確認欄位名稱無重複或前後空白。');
  const indexes = fields.map(f => { const i = headers.indexOf(f); if (i<0) throw Error('缺少欄位 '+f); return i; });
  return rows.map((r,n) => {
    if (r.length !== headers.length) throw Error('第 '+(n+2)+' 列欄位數不符。');
    return indexes.map((i,j) => {
      const v = Number(r[i]);
      if (!r[i].trim() || !Number.isFinite(v) || v<0 || (fields[j]!=='value' && (!Number.isInteger(v)||v>2147483647))) throw Error('第 '+(n+2)+' 列 '+fields[j]+' 的值「'+r[i].slice(0,50)+'」無效。'+(fields[j]==='value'?'請輸入非負金額。':'請使用非負整數。'));
      return v;
    });
  });
}
function organize(payload) {
  const tx = parse(payload.transactions_csv, required);
  const endpoints = new Set();
  for (const [a,b] of tx) { endpoints.add(a); endpoints.add(b); }
  const ids = payload.nodes_csv ? parse(payload.nodes_csv,['nodeid']).map(r=>r[0]) : [...endpoints];
  const known = new Set(ids);
  if (known.size!==ids.length || ids.length>20000 || [...endpoints].some(id=>!known.has(id))) throw Error('帳戶清單必須包含全部交易端點、無重複且最多 20,000 個帳戶。');
  const nodes = new Map(ids.sort((a,b)=>a-b).map(id=>[id,{times:[],incoming:new Set(),outgoing:new Set(),neighbors:new Set(),ins:0,outs:0}]));
  const pairs = new Map();
  let min = Infinity, max = 0;
  for (const [a,b,amount,time] of tx) {
    const from = nodes.get(a), to = nodes.get(b);
    from.times.push(time); to.times.push(time); from.outs++; to.ins++;
    from.outgoing.add(b); to.incoming.add(a); from.neighbors.add(b); to.neighbors.add(a);
    if (Math.max(from.neighbors.size,to.neighbors.size)>1000) throw Error('單一帳戶最多 1,000 個鄰居。');
    const key = a+','+b;
    if (!pairs.has(key)) pairs.set(key,{sourceNodeId:a,targetNodeId:b,transaction_count:0,amount_sum:0});
    const edge = pairs.get(key); edge.transaction_count++; edge.amount_sum+=amount;
    min=Math.min(min,time); max=Math.max(max,time);
  }
  return {nodes,tx,edges:[...pairs.values()],min,max};
}
function features(id,n,nodes) {
  const times=n.times.sort((a,b)=>a-b);
  const gaps=times.slice(1).map((t,i)=>t-times[i]).sort((a,b)=>a-b);
  const mid=Math.floor(gaps.length/2);
  const median=gaps.length?(gaps[mid]+gaps[Math.floor((gaps.length-1)/2)])/2:0;
  let links=0;
  const second=new Set();
  for(const neighbor of n.neighbors) for(const other of nodes.get(neighbor).neighbors) {
    if(n.neighbors.has(other)) links += other===neighbor ? 2 : 1;
    else if(other!==id) second.add(other);
  }
  const degree=n.neighbors.size;
  return [n.ins,n.outs,new Set(times).size,gaps.length?(times.at(-1)-times[0])/gaps.length:0,median,n.incoming.size,n.outgoing.size,degree,degree>1?links/(degree*(degree-1)):0,second.size];
}
function layer(input,nodes,weights,prefix,relu) {
  const out=new Map();
  const left=weights[prefix+'.lin_l.weight'], right=weights[prefix+'.lin_r.weight'], bias=weights[prefix+'.lin_l.bias'];
  for(const [id,own] of input) {
    const mean=new Float64Array(own.length);
    let count=0;
    for(const neighbor of nodes.get(id).neighbors) if(neighbor!==id){
      const values=input.get(neighbor);count++;
      for(let i=0;i<mean.length;i++) mean[i]+=values[i];
    }
    out.set(id,left.map((w,j)=>{
      let total=bias[j];
      for(let i=0;i<w.length;i++) total+=w[i]*mean[i]/Math.max(1,count)+right[j][i]*own[i];
      return relu?Math.max(0,total):total;
    }));
  }
  return out;
}
function treeScore(model,raw){
  let margin=Math.log(model.base/(1-model.base));
  for(const tree of model.trees){
    let node=0;
    while(tree.left_children[node]>=0) node=Math.fround(raw[tree.split_indices[node]])<Math.fround(tree.split_conditions[node])?tree.left_children[node]:tree.right_children[node];
    margin+=tree.split_conditions[node];
  }
  return sigmoid(margin);
}
let model;
self.onmessage=async({data:{path,payload}})=>{
  try {
    self.postMessage({progress:'1 / 3 檢查交易與帳戶…'});
    const {nodes,tx,edges,min,max}=organize(payload);
    const bytes=new TextEncoder().encode(JSON.stringify(payload));
    const digest=await crypto.subtle.digest('SHA-256',bytes);
    const audit={accounts:nodes.size,transactions:tx.length,min_step:min,max_step:max,input_sha256:Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join(''),warnings:['資料只在目前瀏覽器內計算。請使用同一期間的完整交易紀錄。']};
    if(path==='validate'){ self.postMessage({value:{audit}});return; }
    if(!model){const r=await fetch('./frozen.json');if(!r.ok) throw Error('模型載入失敗');model=await r.json();}
    self.postMessage({progress:'2 / 3 計算完整交易脈絡的帳戶特徵…'});
    const raw=new Map(), input=new Map();
    for(const [id,n] of nodes){
      const values=features(id,n,nodes); raw.set(id,values);
      input.set(id,values.map((v,i)=>Math.fround((Math.log1p(v)-model.mean[i])/model.std[i])));
    }
    self.postMessage({progress:'3 / 3 執行 GraphSAGE 與 XGBoost，建立查核清單…'});
    const hidden=layer(input,nodes,model.weights,'conv1',true);
    const logits=layer(hidden,nodes,model.weights,'conv2',false);
    const {columns,thresholds,version,files}=model.manifest;
    const rows=Array.from(raw,([nodeid,values])=>{
      const x=treeScore(model,values),g=sigmoid(logits.get(nodeid)[0]);
      return {nodeid,xgboost_score:x,graphsage_score:g,xgboost_pred:Number(x>=thresholds.xgboost),graphsage_pred:Number(g>=thresholds.graphsage),features:Object.fromEntries(columns.map((c,i)=>[c,values[i]]))};
    });
    self.postMessage({value:{rows,transactions:tx,edges,audit,thresholds,version,model_hashes:files}});
  }catch(e){self.postMessage({error:e.message});}
};
