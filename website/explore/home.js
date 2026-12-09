// Frozen GraphSAGE evaluation: public_five_20261123/metrics.csv.
const found = 273, total = 361, falsePositive = 47;
const percent = 100 * found / total;
document.querySelector('#percent').textContent = percent.toFixed(1) + '%';
document.querySelector('#found').textContent = found.toLocaleString();
document.querySelector('#missed').textContent = (total - found).toLocaleString();
document.querySelector('#false-positive').textContent = falsePositive;
document.querySelector('#precision').textContent = (100 * found / (found + falsePositive)).toFixed(1) + '%';
document.querySelector('#context').textContent = '同一 AMLSim 合成資料集內保留的 4,000 個測試帳戶，其中 361 個有標記；不是獨立外部驗證，也不代表真實銀行效能。';
