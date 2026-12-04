"""用系統 Chrome 對本機 Streamlit 平台擷取 Demo 備援截圖。

用法（另開終端機先執行 `uv run streamlit run app/Home.py --server.port 8599`）：
    uv run --no-project --with playwright python scripts/11_capture_demo_screenshots.py docs/demo_backup

需要已安裝 Google Chrome（不另外下載瀏覽器）。
"""
import sys
import time
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import sync_playwright

BASE = "http://localhost:8599/"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def settle(page):
    time.sleep(1.0)
    for _ in range(120):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    time.sleep(2.5)


def open_view(page, view):
    page.goto(BASE + "?view=" + quote(view))
    page.wait_for_selector('[data-testid="stSidebar"]', timeout=60000)
    settle(page)


def choose(page, label, value):
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label).first
    box.locator('input').click()
    page.keyboard.type(str(value))
    time.sleep(0.5)
    page.keyboard.press("Enter")
    settle(page)


def radio(page, text):
    page.locator('[data-testid="stRadio"] label').filter(has_text=text).first.click()
    settle(page)


def shot(page, name):
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path), full_page=True)
    print("saved", path.name)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 2000}, device_scale_factor=1)

    open_view(page, "研究總覽"); shot(page, "01_研究總覽")
    open_view(page, "資料鑑識"); shot(page, "02_資料鑑識")
    open_view(page, "模型實驗"); shot(page, "03_模型實驗")

    for name, filt, node in [("04a_帳戶767_圖模型抓到", "全部", 767),
                             ("04b_帳戶2828_假陽性", "假陽性 FP", 2828),
                             ("04c_帳戶3774_三模型皆漏判", "三模型皆漏判", 3774)]:
        open_view(page, "帳戶與網絡")
        radio(page, filt)
        choose(page, "搜尋或選取帳戶 ID", node)
        shot(page, name)

    open_view(page, "解釋證據")
    choose(page, "有 SHAP 證據的帳戶", 12600)
    shot(page, "05_SHAP_帳戶12600")

    open_view(page, "研究驗證")
    radio(page, "解釋可靠性"); shot(page, "06a_研究驗證_解釋可靠性")
    radio(page, "圖與時間"); shot(page, "06b_研究驗證_圖與時間")

    open_view(page, "方法與來源"); shot(page, "07_方法與來源")
    browser.close()
