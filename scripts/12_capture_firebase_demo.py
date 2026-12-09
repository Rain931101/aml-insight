"""擷取 Firebase 網站的 Demo 備援截圖，並輸出每一步畫面上的文字供核對。

用法：
    uv run --no-project --with playwright python scripts/12_capture_firebase_demo.py docs/demo_backup_firebase

需要已安裝 Google Chrome（不另外下載瀏覽器）。網站內容在 iframe 中，所以讀取 iframe 的文字。
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

BASE = "https://aml-insight-research-2026.web.app"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def frame(page):
    for f in page.frames:
        if f != page.main_frame and f.url.startswith(BASE):
            return f
    return page.main_frame


def wait_text(page, text, timeout=40):
    for _ in range(timeout * 2):
        try:
            if text in frame(page).locator("body").inner_text():
                time.sleep(1.5)
                return
        except PlaywrightError:
            pass  # iframe 還在載入或切換中，稍後再試
        time.sleep(0.5)
    raise RuntimeError(f"等不到文字：{text}")


def shot(page, name):
    page.screenshot(path=str(OUT / f"{name}.png"))
    text = frame(page).locator("body").inner_text()
    (OUT / f"{name}.txt").write_text(text, encoding="utf-8")
    print("saved", name)


def click_text(page, text):
    frame(page).get_by_text(text, exact=False).first.click()
    time.sleep(2)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 900})

    page.goto(BASE + "/")
    wait_text(page, "這批轉帳")
    shot(page, "01_首頁")

    page.goto(BASE + "/explore/analyze/?demo=1")
    wait_text(page, "優先查核帳戶")
    shot(page, "02_試查結果排序")
    click_text(page, "查看目前排名第一的帳戶")
    shot(page, "03_試查帳戶100原因")

    page.goto(BASE + "/explore/")
    wait_text(page, "#767")
    shot(page, "04_查交易往來_767")

    page.goto(BASE + "/explore/overview/")
    wait_text(page, "模型判對多少")
    shot(page, "05_模型表現_E1_S2")

    page.goto(BASE + "/explore/overview/?mode=errors")
    wait_text(page, "漏報案例")
    shot(page, "06_誤判案例")

    page.goto(BASE + "/explore/lab/")
    wait_text(page, "01 / 原始交易")
    shot(page, "07_研究過程_767")
    browser.close()
