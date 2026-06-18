import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
OUT = ROOT / "_preview"
OUT.mkdir(exist_ok=True)

targets = sys.argv[1:] or [p.name for p in sorted((ROOT / "slides").glob("*.html"))]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    for name in targets:
        f = ROOT / "slides" / name
        page.goto(f.as_uri())
        page.wait_for_timeout(3500)  # 等 webfont 加载
        page.screenshot(path=str(OUT / (f.stem + ".png")))
        print("shot:", f.stem)
    browser.close()
