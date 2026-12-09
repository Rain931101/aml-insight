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

## 2026-12-09 介面修正（P0）

- 分析交易資料：載入小組研究資料時，排序表多兩欄「資料集（seed 0）」與「實際標籤」（只公開 test 帳戶標籤），預設只顯示 4,000 個測試帳戶，並列出測試帳戶的找到／誤報數。切分檔 `explore/analyze/research-split.json` 由主 repo 的 `scripts/14_export_web_split.py` 產生，test 帳戶與 E1 封存完全一致。使用者自行上傳的資料不顯示這兩欄。
- 各頁加模型版本標籤：分析頁、跨資料比較與三段時間切分標「探索性補強｜2026-11-23」，模型表現頁標「E1 定稿｜2026-11-16」。
- 跨資料比較表：原研究保留測試組 XGBoost 由 245／116 更正為 246／115（與 11/23 封存 F1 0.74772 及瀏覽器重跑一致）。
- 跨資料比較與三段時間切分加註：原始結果檔與產生程式尚未收入 GitHub repo。
- 發布前需重新產生 `website-source.zip`，否則「下載網站原始碼」會是舊版本。

## 2026-12-09 首頁（工作總覽）

- 加三個研究問題的白話說明與資料聲明（AMLSim 合成資料，非真實銀行資料）。
- 頂端三格改為 E1 定稿主結果：S2 平均 AP GraphSAGE 0.8835、XGBoost 0.8300、規則式 0.2051（5 seeds，由 `explore/lab/evaluation.json` 重算一致）。
- 原 GraphSAGE 找到／誤報圖仍是 2026-11-23 模型，加上「探索性補強」標籤。
- 新增「簡報案例」：#12600、#767、#12385、#3774、#2828，一鍵打開研究過程的模型評估（E1、S2、seed 0）。
- 打開或重新整理網站一律從網址決定頁面（根網址＝工作總覽），不再跳回上次看的頁面；上一頁／下一頁不受影響。

## 2026-12-09 統一用詞

全站畫面文字統一為（左側選單「名詞解釋」可查完整定義）：

| 意思 | 統一用詞 | 不再使用 |
| --- | --- | --- |
| 資料集給的答案 | 有標記／未標記 | 詐欺、異常、資料標記 1、標籤 1、正常 |
| 分數達到固定門檻 | 提示／未提示 | 超過門檻、預測 1／0 |
| 錯誤類型 | 誤報／漏掉 | 漏報、多提示 |
| 模型名稱 | GraphSAGE（往來網絡模型）、XGBoost（交易行為模型）、規則式（對照組） | GNN、XGB、Rule-based、人工規則、帳戶行為 |

GNNExplainer、SHAP 等方法名稱保留原文。
