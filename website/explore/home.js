// Frozen GraphSAGE evaluation: public_five_20261123/metrics.csv.
const found = 273, total = 361, falsePositive = 47;
const percent = 100 * found / total;
document.querySelector('#percent').textContent = percent.toFixed(1) + '%';
document.querySelector('#found').textContent = found.toLocaleString();
document.querySelector('#missed').textContent = (total - found).toLocaleString();
document.querySelector('#false-positive').textContent = falsePositive;
document.querySelector('#precision').textContent = (100 * found / (found + falsePositive)).toFixed(1) + '%';
document.querySelector('#recall-chart').style.setProperty('--share', percent + '%');
document.querySelector('#precision-chart').style.setProperty('--share', (100 * found / (found + falsePositive)) + '%');
