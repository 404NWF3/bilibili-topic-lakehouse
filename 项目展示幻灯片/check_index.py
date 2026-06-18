from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((ROOT / "index.html").as_uri() + "?ov=grid")
    page.wait_for_timeout(6000)
    page.screenshot(path=str(ROOT / "_preview" / "index-overview.png"))
    # 进入演示模式看第一页
    page.keyboard.press("Enter")
    page.wait_for_timeout(2500)
    page.screenshot(path=str(ROOT / "_preview" / "index-present.png"))
    browser.close()
    print("pageerror:", errors if errors else "none")
