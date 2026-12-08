# AML Insight 網站

Firebase Hosting 的靜態網站原始碼；保留原生 HTML、CSS、JavaScript 與瀏覽器 Web Worker 推論架構。

## 本機執行

在本目錄執行 `python3 -m http.server 8536`，開啟 http://localhost:8536/ 。不需要 Python 推論服務；公開網站在瀏覽器內處理匯入的交易資料。

## 發布

`firebase deploy --only hosting --project aml-insight-research-2026`

正式網站：https://aml-insight-research-2026.web.app/

## 評估邊界

首頁為 GraphSAGE S2 seed 0 固定模型、門檻 0.70374 的原研究保留測試組：4,000 帳戶、361 正例、TP 273、FP 47、FN 88、TN 3592。召回率 75.6%，精確率 85.3%。此為同一合成資料集內切分，不是獨立外部驗證。

其餘四份資料位於跨資料比較；環狀與多方匯入有相同交易，小範例僅 4 正例，IBM 有標籤及時間尺度差異。資料來源：repo 的 `reports/public_five_20261123/metrics.csv`。

修改介面請參考 DESIGN_SYSTEM.md。`website-source.zip` 為同一版本可下載原始碼，不包含自身。
