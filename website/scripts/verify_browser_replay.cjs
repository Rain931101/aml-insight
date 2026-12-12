// Replay the actual worker against the group's raw research snapshot.
const fs=require('fs'),path=require('path'),vm=require('vm'),{webcrypto}=require('crypto');
const site=path.resolve(__dirname,'..'),dir=path.join(site,'explore/analyze');
const candidates=[process.env.AML_RESEARCH_ROOT,path.dirname(site),path.join(path.dirname(site),'aml-insight-git'),path.join(path.dirname(path.dirname(site)),'aml-insight-git')].filter(Boolean);
const research=candidates.find(p=>fs.existsSync(path.join(p,'experiments/research-extension-20261123/gnn-full-seed0/predictions.csv')));
if(!research)throw Error('請設定 AML_RESEARCH_ROOT 指向含封存實驗的研究目錄。');
let output;
const context=vm.createContext({TextEncoder,crypto:webcrypto,self:{postMessage:v=>output=v},fetch:async()=>({ok:true,json:async()=>JSON.parse(fs.readFileSync(path.join(dir,'frozen.json'),'utf8'))})});
context.importScripts=file=>vm.runInContext(fs.readFileSync(path.join(dir,file),'utf8'),context);
vm.runInContext(fs.readFileSync(path.join(dir,'browser-inference.js'),'utf8'),context);
(async()=>{
 await context.self.onmessage({data:{path:'predict',payload:{transactions_csv:fs.readFileSync(path.join(dir,'example-transactions.csv'),'utf8'),nodes_csv:fs.readFileSync(path.join(dir,'research-nodes.csv'),'utf8')}}});
 if(output.error)throw Error(output.error);
 const byId=new Map(output.value.rows.map(r=>[r.nodeid,r]));
 const summary={accounts:byId.size,transactions:output.value.audit.transactions,models:{}};
 if(byId.size!==20000||summary.transactions!==120558)throw Error('Incomplete research input');
 for(const [run,model] of [['gnn-full-seed0','graphsage'],['tabular-full-seed0','xgboost']]){
  const lines=fs.readFileSync(path.join(research,'experiments/research-extension-20261123',run,'predictions.csv'),'utf8').trim().split(/\r?\n/);const keys=lines.shift().split(',');
  let max=0,mismatch=0;
  for(const line of lines){const values=line.split(','),r=Object.fromEntries(keys.map((k,i)=>[k,Number(values[i])])),actual=byId.get(r.nodeid);max=Math.max(max,Math.abs(actual[model+'_score']-r[model+'_score']));mismatch+=actual[model+'_pred']!==r[model+'_pred'];}
  summary.models[model]={test_accounts:lines.length,max_score_difference:max,prediction_mismatches:mismatch};
  if(max>1e-5||mismatch)throw Error(model+' differs from sealed research predictions');
 }
 fs.writeFileSync(path.join(site,'browser-replay-verification.json'),JSON.stringify(summary,null,2)+'\n');
 console.log(JSON.stringify(summary,null,2));
})().catch(e=>{console.error(e);process.exitCode=1;});
