// Frozen GraphSAGE evaluation: public_five_20261123/metrics.csv.
const found = 273, total = 361, falsePositive = 47;
const percent = 100 * found / total;
document.querySelector('#dataset').textContent = '原研究測試組';
document.querySelector('#percent').textContent = percent.toFixed(1) + '%';
document.querySelector('.ring').style.setProperty('--portion', percent + '%');
document.querySelector('#found').textContent = found.toLocaleString();
document.querySelector('#missed').textContent = (total - found).toLocaleString();
document.querySelector('#false-positive').textContent = falsePositive;
document.querySelector('#precision').textContent = (100 * found / (found + falsePositive)).toFixed(1) + '%';
document.querySelector('#context').textContent = '同一 AMLSim 合成資料集內保留的 4,000 個測試帳戶，其中 361 個有標記；不是獨立外部驗證，也不代表真實銀行效能。';
const chart = document.querySelector('.columns');
const item = document.createElement('div');
item.style.setProperty('--level', percent + '%');
item.innerHTML = '<b>' + percent.toFixed(1) + '%</b><span class="column"><i></i></span><span>原研究測試組 · 召回率</span>';
chart.append(item);
