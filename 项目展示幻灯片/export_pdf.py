"""把 slides/*.html 逐页打印成 PDF 并合并为一份交付文件。"""
import io
from pathlib import Path
from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).parent
SLIDES = sorted((ROOT / "slides").glob("*.html"))
OUT = ROOT / "Bilibili Topic Lakehouse · 课程汇报.pdf"

writer = PdfWriter()
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    for f in SLIDES:
        page.goto(f.as_uri())
        page.wait_for_timeout(3500)  # 等 webfont + 截图加载
        pdf_bytes = page.pdf(width="1920px", height="1080px", print_background=True, page_ranges="1")
        for pg in PdfReader(io.BytesIO(pdf_bytes)).pages:
            writer.add_page(pg)
        print("pdf:", f.stem)
    browser.close()

with open(OUT, "wb") as fh:
    writer.write(fh)
print("saved:", OUT, f"({OUT.stat().st_size/1024/1024:.1f} MB, {len(writer.pages)} pages)")
