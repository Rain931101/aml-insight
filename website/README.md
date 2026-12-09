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


## 2026-12-09 研究資料核對

- 內建試查改用 `20K_fanin200cycle200` 完整 120,558 筆交易與 20,000 個帳戶，交易 CSV 與研究原始檔 SHA-256 一致。移除原先 73 筆人工示範及虛構的格式範例。
- `research-data-audit.json` 記錄來源核對結果；執行 `python3 scripts/audit_research_data.py` 重跑。來源檔案位於同層的 `aml-insight-git`、`aml-insight-publish`。
- `browser-replay-verification.json` 記錄實際 Worker 對完整研究快照推論與封存測試分數的差異；執行 `node scripts/verify_browser_replay.cjs` 重跑。修正 XGBoost 分裂閾值必須以 float32 比較，兩個模型各 4,000 個測試帳戶的分類均與封存一致。
- 首頁與瀏覽器推論使用 2026-11-23 固定模型；模型表現／誤判案例使用 2026-11-16 E1 封存結果。兩組版本不得混為同一次實驗。
- 研究原始資料本身為 AMLSim 合成資料；不是銀行實際交易。保留測試結果與包含所有分割的完整快照推論分開呈現。使用者自行上傳的交易另標為使用者匯入。


## 組員修改網站

完整網站位於本儲存庫的 `website/`；首頁、共用樣式、研究資料與瀏覽器推論模型均已包含。一般介面修改與本機試查不需要另裝 npm 套件、Python 模型套件或啟動後端。

```sh
git clone https://github.com/Rain931101/aml-insight.git
cd aml-insight
git switch -c feat/website-your-change
cd website
python3 -m http.server 8536
```

開啟 http://localhost:8536/，不要直接雙擊 HTML，否則研究資料與 Worker 可能無法載入。

| 要修改的部分 | 檔案位置（相對 website） |
| --- | --- |
| 首頁文字與區塊 | `view.html`、`explore/home.css`、`explore/home.js` |
| 全站選單與工作區 | `explore/site.js`、`explore/site.css`、`explore/workspace-shell.css` |
| 資料分析與公開資料集試查 | `explore/analyze/view.html`、`explore/analyze/analyze.js` |
| 模型表現、誤判案例、查核紀錄 | `explore/overview/view.html`、`explore/overview/overview.js` |
| 帳戶交易網絡 | `explore/view.html`、`explore/app.js` |
| 研究六階段 | `explore/lab/view.html`、`explore/lab/lab.js` |

先閱讀 `DESIGN_SYSTEM.md`。修改後檢查桌面和手機畫面，再提交分支並在 GitHub 建立 Pull Request 合併至 `main`。僅有儲存庫寫入權限的成員能直接推送；其他成員可以 fork 後提出 Pull Request。

```sh
# 回到儲存庫根目錄後執行
git add website
git commit -m "Update website"
git push -u origin feat/website-your-change
```

GitHub 上的修改不會自動發布到 Firebase；部署仍依上方發布指令進行。不要提交 `.firebase/` 快取、登入憑證或私人資料。

`research-data-audit.json` 與 `browser-replay-verification.json` 是已完成的核對結果，可直接閱讀。重跑 `website/scripts/` 的兩支研究核對程式需要原作者的完整研究檔案與既有目錄配置；這不是啟動網站的必要步驟。
