// Values come from the group research audit, verified against archived reports.
try {
  const response = await fetch('./research-data-audit.json');
  if (!response.ok) throw Error('研究結果讀取失敗');
  const audit = await response.json();
  const result = audit.public_fixed_model_metrics.find(row => row.dataset === '20K_fanin200cycle200' && row.model === 'graphsage');
  if (!result) throw Error('找不到研究結果');
  const found = Number(result.tp), total = Number(result.positive), falsePositive = Number(result.fp);
  const percent = 100 * found / total;
  document.querySelector('#percent').textContent = percent.toFixed(1) + '%';
  document.querySelector('#found').textContent = found.toLocaleString();
  document.querySelector('#missed').textContent = (total-found).toLocaleString();
  document.querySelector('#false-positive').textContent = falsePositive;
  document.querySelector('#precision').textContent = (100 * found / (found+falsePositive)).toFixed(1) + '%';
  document.querySelector('#recall-chart').style.setProperty('--share', percent + '%');
  document.querySelector('#precision-chart').style.setProperty('--share', (100 * found / (found+falsePositive)) + '%');
} catch (error) {
  document.querySelector('#context').textContent = '研究來源紀錄暫時無法讀取；目前顯示已核對的封存結果，請重新整理後再核對。';
}
