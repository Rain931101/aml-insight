# AML Insight — 智慧金流風險分析平台

**結合圖神經網路與可解釋人工智慧之異常金流偵測與潛在洗錢網絡分析系統**
*An Explainable Graph Neural Network System for Suspicious Transaction Detection and Potential Money Laundering Network Analysis*

🔗 **線上平台**：<https://aml-insight-research-2026.web.app/>（Firebase Hosting；可上傳交易 CSV，模型在瀏覽器內執行，資料不會上傳伺服器）
🔗 **研究工作台（備用）**：<https://aml-insight-apphome-1chuw9.streamlit.app/>（Streamlit Community Cloud；只讀封存結果，閒置 12 小時會休眠）

> ⚠️ 研究用途。資料為 IBM AMLSim 合成資料；模型分數只代表模型在特定資料與設定下的預測，**不是犯罪證據**，也不代表在真實銀行環境中的效能。

## 研究問題

- **RQ1** 圖結構資訊是否能改善異常金流偵測？（Rule-based vs. XGBoost vs. GraphSAGE）
- **RQ2** SHAP 與 GNNExplainer 能否提供忠實且穩定的判斷依據？
- **RQ3** 模型在時間切分、不同隨機種子、圖結構消融下是否穩定？

以上皆為待驗證問題，結果請見 `reports/`（隨進度更新）。

## 目前進度

- [x] Week 1：環境、資料取得、資料檢查、標籤與洩漏分析、資料字典、建模決策初稿
- [x] Week 2：特徵工程、Rule-based、XGBoost、評估流程
- [x] Week 3：圖建構、GraphSAGE
- [x] Week 4–5：模型比較（E1 五 seeds 正式結果）、SHAP、GNNExplainer、消融
- [x] Week 6–7：Firebase 線上平台與 Streamlit 研究工作台（皆已部署）、時間轉移與穩定性分析、系統整合
- [x] Week 8 文件：資料與方法（[`docs/methods_data_and_graph.md`](docs/methods_data_and_graph.md)）、研究補強報告（[`reports/research_extension_2026-11-23/research_report.md`](reports/research_extension_2026-11-23/research_report.md)）、系統設計（[`docs/system_design.md`](docs/system_design.md)）、Demo 腳本（[`docs/demo_script.md`](docs/demo_script.md)）
- [ ] Week 8 收尾：論文整合、簡報、Demo 彩排

## Week 1 主要資料發現

詳見 [`docs/data_dictionary.md`](docs/data_dictionary.md) 與 [`reports/week1/02_label_quality.md`](reports/week1/02_label_quality.md)。

1. 標籤只在**帳戶層級**（`isFraud`）；交易沒有標籤 → 主任務為帳戶節點分類。
2. `fraudStep` 為單向洩漏欄位，已排除。
3. 金額 < 100 的交易 100% 發生在詐欺帳戶之間（模擬器產物），實驗需同時報告「含金額」與「控制金額」兩種設定。

## 快速開始

需求：macOS / Linux、[uv](https://docs.astral.sh/uv/)、git。XGBoost 在 macOS 需要 OpenMP（`brew install libomp`）。

```bash
git clone https://github.com/<your-account>/aml-insight.git
cd aml-insight
uv sync                                             # 建立 .venv 並安裝所有套件
bash scripts/00_fetch_amlsim_samples.sh             # 下載 AMLSim 並解壓 20K 樣本到 data/raw/
uv run python scripts/01_inspect_files.py           # 檔案/欄位/品質檢查
uv run python scripts/02_label_quality_analysis.py  # 標籤/比例/洩漏分析
uv run pytest                                       # 基本測試
```

> 註：torch 限制為 `<2.12`，因為 2.12 以後不再提供 macOS 13 的 wheel。

## Member A：資料與圖建置

取得 AMLSim 樣本後，以下流程會輸出帳戶特徵、S1/S2 Parquet、NetworkX/PyG 圖資料、EDA 圖與資料檢查報告：

```bash
uv run python scripts/03_build_features_graph.py
uv run python scripts/04_eda.py
uv run python scripts/05_leakage_check.py
uv run python scripts/06_build_e2_variants.py
uv run python scripts/07_create_member_a_notebooks.py
uv run python scripts/08_embed_member_a_notebook_outputs.py
```

PyG 檔案會輸出到 `data/processed/graph_s1.pt`、`data/processed/graph_s2.pt`（`x`, `edge_index`, `edge_attr`, `y`, `node_id`）；`graph.pt` 是 S1 相容名稱。原始與衍生資料仍由 `.gitignore` 排除；執行腳本即可重建。Notebook 驗算與圖表在 `notebooks/A_week1_verify.ipynb`、`notebooks/A_week1_eda.ipynb`。

同一流程另產生 E3 的 `time_train_features.parquet` / `time_test_features.parquet`（別名 `account_features_steps1_89.parquet` / `account_features_steps90_149.parquet`）、`feature_groups.json` 與含資料/code 版本、視窗和交易/邊數的 `time_windows.json`。每個時間窗的帳戶與圖結構特徵只由該窗交易重建。

## 成員 C：GraphSAGE

在 A 的 `03_build_features_graph.py` 之後執行，訓練 S1/S2 × seeds 0–4（CPU 約 30 分鐘）：

```bash
uv run python scripts/09_train_graphsage.py
uv run python scripts/09_train_graphsage.py --setting S2 --seed 0   # 只跑一組
```

- 特徵、帳戶切分與欄位順序直接沿用 B 的 `load_features` / `stratified_split`，確保三個模型的比較條件一致。
- 2 層 GraphSAGE（mean 聚合），轉帳邊加上反向邊；不使用 `edge_attr`，所以 S2 不會帶入金額。
- 特徵先做 signed log1p，再用 **train 帳戶**的平均與標準差標準化；loss 只用 train 標籤。
- 超參數與 epoch 只依 validation AP 選擇。test 帳戶只輸出分數，test 指標由 B 的 `finalize` 計算一次。
- 輸出在 `data/processed/C/E1-<S>-seed<k>/`（`validation.csv`、`test.csv`、`metadata.json`），可直接填入 B config 的 `graphsage:` 區塊。

## 線上平台（Firebase Hosting）

- 網址：<https://aml-insight-research-2026.web.app/>；Demo 與期末報告以此網站為準。
- 功能：分析交易資料（上傳 CSV 或載入 73 筆示範轉帳，瀏覽器內推論並排序）、查交易往來、模型表現與誤判案例（封存 E1）、研究過程。
- 網站上有兩個 GraphSAGE 版本：「模型表現」頁為 E1 定稿模型（門檻 0.69710）；首頁與「分析交易資料」為 2026-11-23 補強版（門檻 0.70374）。
- 網站原始碼目前未放入本 repo（網站側欄提供下載）；網站上的三段時間切分與跨資料比較結果，本 repo 也尚無封存紀錄。
- Demo 操作與備援截圖：[`docs/demo_script.md`](docs/demo_script.md)、[`docs/demo_backup_firebase/`](docs/demo_backup_firebase/)。

## 研究工作台雲端部署（Streamlit Community Cloud，備用）

- 網址：<https://aml-insight-apphome-1chuw9.streamlit.app/>；push 到 `main` 後會自動重新部署。
- 入口檔：`app/Home.py`；雲端依賴：`app/requirements.txt`（只裝平台需要的輕量套件，不裝 torch/XGBoost）。
- 雲端第一次開啟時，會自動從 AMLSim 官方 repo（固定 commit）下載 3 個 20K 樣本，約 4 MB，不需要另外上傳資料。
- 部署：到 <https://share.streamlit.io> 用 GitHub 登入 → Create app → 選本 repo、branch `main`、Main file path `app/Home.py`，Python 選 3.12。
- 之後新增的頁面若需要新套件，要同步加進 `app/requirements.txt`；需要模型分數等 `data/processed/` 檔案的頁面，雲端目前沒有這些檔案。

## 專案結構

```
aml-insight/
├── app/                    # Streamlit 研究工作台（備用；線上平台為 Firebase）
├── configs/                # 實驗設定檔（YAML）
├── data/
│   ├── raw/                # 原始資料（不進 git，由腳本重建）
│   ├── interim/            # 清理後中間資料
│   ├── processed/          # 特徵、圖資料
│   └── external/           # AMLSim 原始 repo（不進 git）
├── docs/                   # 資料字典、建模決策、週計畫、會議紀錄
├── experiments/            # 每個實驗的 config、seed、指標輸出
├── models/                 # 訓練好的模型（不進 git）
├── notebooks/              # EDA 與教學 notebook
├── reports/                # 自動產生的報告與圖表
├── scripts/                # 可執行流程腳本（00_、01_ … 依序）
├── src/aml_insight/
│   ├── data/               # 讀取、驗證、切分
│   ├── features/           # 特徵工程
│   ├── graph/              # 圖建構（NetworkX / PyG Data）
│   ├── models/             # rule-based、XGBoost、GraphSAGE
│   ├── explain/            # SHAP、GNNExplainer
│   ├── evaluation/         # 指標、實驗流程
│   └── viz/                # 圖表與網絡視覺化
└── tests/
```

## 資料來源

IBM AMLSim：<https://github.com/IBM/AMLSim>（官方 repo 內 `sample/*.tgz` 20K 樣本）。使用的 commit 記錄於 `data/raw/AMLSIM_COMMIT.txt`。

## 研究倫理

- 異常 ≠ 犯罪；系統定位為研究與人工檢視輔助工具，不做帳戶凍結或犯罪判定。
- 所有圖表與數字皆由程式實際執行產生，不使用虛構數據。
- 不使用標籤衍生欄位或測試期間的未來資訊建立特徵。

## 授權

研究與教學用途。AMLSim 資料依其原始授權（Apache-2.0）。


## 成員 B：評估與實驗工具

已新增指標、分層切分、S1/S2 規則、XGBoost validation-only 調參、一次性 test 評估、SHAP／忠實度、特徵消融與五 seeds 設定、來源可追溯的結果彙整。

```bash
uv sync --locked
bash scripts/check_b.sh -q
bash scripts/run_b.sh --help
```

操作與 A／C 接入格式：[docs/member_b_handoff.md](docs/member_b_handoff.md)。
研究方法：[docs/experiment_protocol.md](docs/experiment_protocol.md)。
設定範例：[configs/member_b.example.yaml](configs/member_b.example.yaml)。

目前尚無 A 正式特徵、C GraphSAGE 或時間特徵，因此實作驗證使用測試資料；不代表正式 E1–E5 已完成。E2 包含特徵與圖結構消融；目前提供特徵群組移除，圖結構變體與 GraphSAGE 結果待 A／C。E4 為可解釋 AI 案例分析：B 提供 XGBoost + SHAP，與 C 的 GraphSAGE + GNNExplainer 代表案例對照仍 pending。


## 研究分析工作台（本機改版）

```bash
uv run streamlit run app/Home.py --server.port 8511
```

提供研究總覽、資料鑑識、模型實驗、帳戶與交易網絡、SHAP 解釋及方法來源。
模型結果重播 2026-11-16 的封存 E1 / E5；沒有線上訓練，也不把未完成研究當成結果。
功能、來源及部署邊界見 [平台交接文件](docs/platform_research_workbench.md)。


## 2026-11-23 研究補強

完成55組AMLSim探索性補強與5組Elliptic時間切分方法複驗、圖與特徵消融、
SHAP方向性／背景敏感性、8案例×3種子的GNNExplainer、重複事件與校準診斷。
結果包含時間轉移退步、困難子群召回偏低，以及外部資料上樹模型優於本輪GNN，
不宣稱GNN普遍優勝或真實銀行效能。原test已查看的界線保持揭露。

[研究報告](reports/research_extension_2026-11-23/research_report.md) ·
[執行與重現說明](research/2026-11-23/README.md) ·
[文獻對照](research/2026-11-23/literature_review.md)。
真人驗證依使用者要求略過；新版網站尚未部署，研究成果與網站改版由獨立分支提供審查。


## 網站原始碼與組員協作

正式網站的完整靜態原始碼位於 [`website/`](website/)。組員的預覽指令、頁面檔案位置與修改流程請看 [`website/README.md`](website/README.md#組員修改網站)。
