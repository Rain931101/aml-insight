export function precisionRecall(rows,scoreIndex){
 const sorted=[...rows].sort((a,b)=>b[scoreIndex]-a[scoreIndex]||a[0]-b[0]);
 const positives=rows.reduce((s,r)=>s+r[1],0);let tp=0,fp=0,ap=0,previousRecall=0;const points=[[0,1]];
 for(let i=0;i<sorted.length;){const score=sorted[i][scoreIndex];let j=i;while(j<sorted.length&&sorted[j][scoreIndex]===score){if(sorted[j][1])tp++;else fp++;j++}const recall=positives?tp/positives:0,precision=tp/(tp+fp);ap+=(recall-previousRecall)*precision;points.push([recall,precision]);previousRecall=recall;i=j}
 return {points,ap,positives};
}
export function reviewBudget(rows,scoreIndex,k){const ranked=[...rows].sort((a,b)=>b[scoreIndex]-a[scoreIndex]||a[0]-b[0]);const selected=ranked.slice(0,Math.max(0,Math.min(k,rows.length))),positives=rows.reduce((s,r)=>s+r[1],0),tp=selected.reduce((s,r)=>s+r[1],0);return {rows:selected,tp,fp:selected.length-tp,precision:selected.length?tp/selected.length:0,recall:positives?tp/positives:0,k:selected.length}}
export function timeline(edges,account=null){const bins=Array.from({length:149},(_,i)=>({step:i+1,count:0,amount:0,incoming:0,outgoing:0}));for(const e of edges){if(account!==null&&e[0]!==account&&e[1]!==account)continue;const b=bins[e[3]-1];if(!b)continue;b.count++;b.amount+=e[2];if(account!==null){if(e[1]===account)b.incoming++;if(e[0]===account)b.outgoing++}}return bins}
export function confusion(rows,predIndex){let tp=0,fp=0,tn=0,fn=0;for(const r of rows){if(r[1]){if(r[predIndex])tp++;else fn++}else{if(r[predIndex])fp++;else tn++}}return {tp,fp,tn,fn}}
