const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({
  '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'
})[c]);

export function exportReport(id, fields, evidence, note, limitation) {
  const rows = fields.map(([label,value]) => '<tr><th>'+escape(label)+'</th><td>'+escape(value)+'</td></tr>').join('');
  const html = `<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>帳戶 #${escape(id)} 查核摘要</title>
<style>@page{size:A4;margin:16mm}*{box-sizing:border-box}body{font:16px/1.5 system-ui;color:#252922;max-width:760px;margin:24px auto;padding:0 16px;overflow-wrap:anywhere}h1{font-size:26px}h2{font-size:18px;margin-bottom:4px}p{white-space:pre-wrap;margin-top:4px}table{border-collapse:collapse;width:100%}th,td{padding:5px;text-align:left;border-bottom:1px solid #ddd}th{width:28%}button{padding:10px}@media print{button{display:none}body{margin:0;padding:0;font-size:11pt}}</style>
<button onclick="window.print()">列印或另存 PDF</button><h1>帳戶 #${escape(id)} 查核摘要</h1><p>AML Insight · ${escape(new Date().toLocaleString('zh-TW'))}</p><table>${rows}</table><h2>引用證據</h2><p>${escape(evidence || '未選取交易證據')}</p><h2>人工備註</h2><p>${escape(note || '尚未填寫')}</p><h2>判讀限制</h2><p>${escape(limitation)}</p></html>`;
  const url=URL.createObjectURL(new Blob([html],{type:'text/html;charset=utf-8'}));
  const link=document.createElement('a');
  link.href=url; link.download='AML-帳戶-'+id+'-查核摘要.html'; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),3000);
}
