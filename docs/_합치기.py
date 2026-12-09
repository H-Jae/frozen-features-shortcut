# -*- coding: utf-8 -*-
"""docs/의 01~07 PDF 앞에 표지(_표지.html)를 붙여 실험_전체_모음.pdf 한 권으로 만든다.
필요: Chrome, pypdf.  실행: python docs/_합치기.py
"""
import subprocess, sys
from pathlib import Path
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
PARTS = [
    ("01", "01_제안서_1023.pdf", "01 제안서 (10/23)"),
    ("02", "02_실험보고서_1031.pdf", "02 실험보고서 (10/31, 11/2)"),
    ("03", "03_초보자용_설명서_AtoZ_1103.pdf", "03 초보자용 설명서 AtoZ (11/3)"),
    ("04", "04_조원공유_1117.pdf", "04 조원공유 (11/17)"),
    ("05", "05_추가실험_1206_1208.pdf", "05 추가실험 (12/6, 12/8)"),
    ("06", "06_A몫_결과_1208_1209.pdf", "06 A 몫 결과 (12/8, 12/9)"),
    ("07", "07_발표구성안_1208.pdf", "07 발표구성안 (12/8)"),
]
OUT = HERE.parent / "실험_전체_모음.pdf"


def cover(start_pages, path):
    html = (HERE / "_표지.html").read_text(encoding="utf-8")
    for key, page in start_pages.items():
        html = html.replace("{{p%s}}" % key, str(page))
    tmp = HERE / "_표지_채움.html"
    tmp.write_text(html, encoding="utf-8")
    subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={path}", tmp.as_uri()], check=True, capture_output=True, timeout=120)
    tmp.unlink()
    return len(PdfReader(path).pages)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    readers = [(k, PdfReader(HERE / f), title) for k, f, title in PARTS]
    cover_pdf = HERE / "_표지.pdf"
    n_cover = 1
    for _ in range(3):  # 표지 쪽 수가 정해질 때까지 다시 만든다
        starts, page = {}, n_cover + 1
        for k, r, _t in readers:
            starts[k] = page
            page += len(r.pages)
        got = cover(starts, cover_pdf)
        if got == n_cover:
            break
        n_cover = got
    w = PdfWriter()
    w.append(str(cover_pdf), outline_item="표지 · 목차 · 전체 실험 표")
    for k, r, title in readers:
        w.append(r, outline_item=title)
    w.add_metadata({"/Title": "Shortcut learning 실험 전체 모음"})
    with open(OUT, "wb") as f:
        w.write(f)
    cover_pdf.unlink()
    print(OUT.name, len(PdfReader(OUT).pages), "쪽", f"{OUT.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
