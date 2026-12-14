"""Xuất README.md của repo sang bản PDF nộp bài (docs/README_CS221.pdf).

Dùng thư viện `markdown` để chuyển README.md -> HTML, rồi dùng `pymupdf`
(fitz.Story) để dàn trang HTML -> PDF trên khổ A4, có đánh số trang.

Chạy: python scripts/build_readme_pdf.py
"""

import re
import sys
from pathlib import Path

import fitz
import markdown

sys.stdout.reconfigure(encoding="utf-8")  # Windows: tránh lỗi in tiếng Việt

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
OUT_PDF = ROOT / "docs" / "README_CS221.pdf"
GITHUB_BLOB_BASE = "https://github.com/vanductan-NLT/CS221/blob/main/"

# fitz.Story không tự dò font hệ thống như trình duyệt: ghi "Calibri"/"Consolas"
# mà không nhúng file font thật thì nó chỉ vẽ bằng font sans-serif cơ bản của
# MuPDF (không có đủ dấu tiếng Việt kiểu ư/ơ/ệ...) rồi âm thầm đổi sang font
# khác (Noto Serif) cho đúng riêng các ký tự đó -> chữ trong cùng một từ bị
# lẫn hai kiểu font. Nhúng thẳng file .ttf của Windows để toàn bộ tài liệu
# dùng đúng một font, có đủ dấu tiếng Việt.
FONTS_DIR = Path("C:/Windows/Fonts")
_FONT_FILES = {
    "calibri.ttf": "VNSans", "calibrib.ttf": "VNSans bold",
    "calibrii.ttf": "VNSans italic", "calibriz.ttf": "VNSans bold italic",
    "consola.ttf": "VNMono", "consolab.ttf": "VNMono bold",
}
for _f in _FONT_FILES:
    if not (FONTS_DIR / _f).exists():
        raise FileNotFoundError(
            f"Thiếu font {FONTS_DIR / _f} - cần Calibri và Consolas (có sẵn trên Windows)."
        )

CSS = """
@font-face { font-family: "VNSans"; src: url("fonts/calibri.ttf"); }
@font-face { font-family: "VNSans"; font-weight: bold; src: url("fonts/calibrib.ttf"); }
@font-face { font-family: "VNSans"; font-style: italic; src: url("fonts/calibrii.ttf"); }
@font-face { font-family: "VNSans"; font-weight: bold; font-style: italic; src: url("fonts/calibriz.ttf"); }
@font-face { font-family: "VNMono"; src: url("fonts/consola.ttf"); }
@font-face { font-family: "VNMono"; font-weight: bold; src: url("fonts/consolab.ttf"); }
@page { margin: 2.2cm 1.8cm 2cm 1.8cm; }
* { box-sizing: border-box; }
body {
    font-family: "VNSans", sans-serif;
    font-size: 10.5pt;
    line-height: 1.45;
    color: #1a1a1a;
}
h1 {
    font-size: 19pt;
    color: #16325c;
    border-bottom: 2px solid #16325c;
    padding-bottom: 6px;
    margin-top: 0;
}
h2 {
    font-size: 14.5pt;
    color: #16325c;
    border-bottom: 1px solid #c7d3e0;
    padding-bottom: 3px;
    margin-top: 22px;
}
h3 {
    font-size: 12.5pt;
    color: #1f4e8c;
    margin-top: 16px;
}
h4 {
    font-size: 11pt;
    color: #2b5fa8;
    margin-top: 12px;
}
a { color: #1f4e8c; }
.tocitem { color: #1f4e8c; }
table {
    border-collapse: collapse;
    width: 100%;
    margin: 10px 0 14px 0;
    font-size: 9pt;
}
th, td {
    border: 1px solid #b9c4d0;
    padding: 4px 6px;
    text-align: left;
    vertical-align: top;
}
th {
    background-color: #e8eef6;
    color: #16325c;
    font-weight: bold;
}
tr:nth-child(even) td { background-color: #f6f8fb; }
tr { page-break-inside: avoid; }
code {
    font-family: "VNMono", monospace;
    background-color: #eef1f4;
    padding: 1px 3px;
    font-size: 9pt;
}
pre {
    background-color: #272822;
    color: #f0f0f0;
    padding: 8px 10px;
    font-size: 7.5pt;
    line-height: 1.3;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 8px 0 14px 0;
    page-break-inside: avoid;
}
pre code { background-color: transparent; color: inherit; padding: 0; font-size: inherit; }
blockquote {
    border-left: 3px solid #7fae45;
    background-color: #f1f7ea;
    margin: 10px 0;
    padding: 6px 12px;
    color: #3a5a23;
}
img { max-width: 100%; display: block; margin: 10px auto; }
hr { border: none; border-top: 1px solid #c7d3e0; margin: 16px 0; }
li { margin-bottom: 3px; }
"""

HTML_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"></head><body>{body}</body></html>"""


_SUPERSCRIPT = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def _tex_inline_to_text(raw: str) -> str:
    """Đổi vài ký hiệu LaTeX inline (README dùng cho GitHub) sang chữ thường,
    vì markdown.markdown() không render công thức toán (không có MathJax)."""
    s = raw.replace(r"\times", "×").replace(r"\Delta", "Δ")
    s = re.sub(r"\{,\}", ",", s)  # 2{,}15 -> 2,15 (cách viết số thập phân kiểu LaTeX)
    s = re.sub(r"\^\{([^}]+)\}", lambda m: m.group(1).translate(_SUPERSCRIPT), s)
    s = re.sub(r"\^(-?\d+)", lambda m: m.group(1).translate(_SUPERSCRIPT), s)
    return s


def strip_inline_math(text: str) -> str:
    return re.sub(r"\$([^$\n]+)\$", lambda m: _tex_inline_to_text(m.group(1)), text)


def _defang_internal_anchors(body: str) -> str:
    """`[text](#muc-luc-...)` (anchor nội bộ kiểu GitHub) không khớp id mà
    markdown.toc tự sinh cho <h1..h6> -> Story.add_pdf_links() sẽ báo lỗi
    "No destination with id=...". Vì chỉ cần link ngoài (GitHub, slide...)
    bấm được, ta bỏ href của các anchor nội bộ, giữ lại màu xanh bằng span."""
    return re.sub(r'<a href="#[^"]*">(.*?)</a>', r'<span class="tocitem">\1</span>', body, flags=re.S)


def _absolutize_relative_links(body: str) -> str:
    """Link tương đối (notebooks/x.ipynb, docs/y.md...) khi fitz.Story gắn link
    annotation sẽ thành "Launch" (mở file cục bộ theo đường dẫn tương đối) -
    nhiều trình đọc PDF chặn hành động này vì lý do an toàn. Đổi sang URL GitHub
    đầy đủ để luôn bấm mở được, dù xem PDF từ bất cứ đâu."""

    def repl(m: "re.Match[str]") -> str:
        href = m.group(1)
        if href.startswith(("http://", "https://", "mailto:")):
            return m.group(0)
        return f'<a href="{GITHUB_BLOB_BASE}{href}">'

    return re.sub(r'<a href="([^"]+)">', repl, body)


def _force_break_before_first_pre(body: str) -> str:
    """Khối code đầu tiên (cây thư mục, mục 1) rất dài - nếu để nó bắt đầu
    ngay cuối trang thì bị cắt làm đôi, tạo 2 khung đen tách rời nhìn như 2
    đoạn code không liên quan. Ép nó luôn bắt đầu ở đầu trang mới."""
    return body.replace("<pre>", '<pre style="page-break-before: always;">', 1)


def build_html() -> str:
    text = README.read_text(encoding="utf-8")
    text = strip_inline_math(text)
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "sane_lists", "toc"]
    )
    body = _defang_internal_anchors(body)
    body = _absolutize_relative_links(body)
    body = _force_break_before_first_pre(body)
    return HTML_TEMPLATE.format(body=body)


def render_pdf(html: str) -> fitz.Document:
    archive = fitz.Archive(str(ROOT))
    archive.add(str(FONTS_DIR), path="fonts")
    story = fitz.Story(html=html, user_css=CSS, archive=archive)
    mediabox = fitz.paper_rect("a4")
    # Chừa thêm mép trên: fitz.Story đặt dòng/tiêu đề đầu tiên của mỗi trang
    # sát y=0, nên dấu tiếng Việt (ở trên/dưới chữ cái, như ướng/ẫn/ứng/ố) hay
    # nửa trên của dòng nối từ trang trước bị cắt mất ở mép trang.
    where = mediabox + (0, 14, 0, -28)  # chừa chỗ ở chân trang cho số trang

    def rectfn(rect_num, filled):
        return mediabox, where, fitz.Identity

    # write_with_links() (thay vì place()/draw() thủ công) ghi kèm các thẻ
    # <a href="http...​"> thành link annotation PDF bấm được thật sự - Story tự
    # vẽ chữ xanh gạch chân nhưng KHÔNG tự tạo link annotation nếu dùng place()/draw().
    return story.write_with_links(rectfn)


_GHOST_COLORS = [
    tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    for h in ("e8eef6", "f6f8fb", "272822", "f1f7ea")  # th, tr:nth-child(even), pre, blockquote
]


def _is_ghost_fill(fill, tol: float = 0.01) -> bool:
    if fill is None or len(fill) != 3:
        return False
    return any(all(abs(fill[i] - c[i]) < tol for i in range(3)) for c in _GHOST_COLORS)


def _erase_ghost_backgrounds(page: fitz.Page) -> None:
    """fitz.Story thỉnh thoảng vẽ sót một dải nền màu (của bảng/code/blockquote)
    không còn ứng với nội dung thật nào ở đó - có vẻ là lỗi nội bộ khi Story
    tính lại cách chia trang cho bảng/khối dài. Chỉ xử lý khi CHẮC CHẮN là rác
    để không lỡ xoá/che chữ thật của nội dung hợp lệ: nền chạm dù chỉ một phần
    nhỏ vào vùng chữ (kể cả dấu tiếng Việt vốn có thể lồi ra ngoài bbox báo
    cáo) thì GIỮ NGUYÊN, chấp nhận còn sót vài vệt nhỏ còn hơn lỡ che mất chữ -
    đã thử cách "khôn" hơn (so màu chữ, gộp theo hàng...) nhưng đều có ca che
    mất chữ thật, nên quay lại quy tắc đơn giản và an toàn nhất này.
    1. Dải nằm một phần ngoài trang (y < 0 hoặc y > chiều cao trang) - chắc
       chắn là rác, nội dung thật không bao giờ được đặt ở đó.
    2. Dải nằm trong trang nhưng không có chữ thật nào chạm vào (đã nới rộng
       vùng chữ thêm biên an toàn theo chiều dọc) - xoá an toàn."""
    page.clean_contents()

    page_h = page.rect.height
    # Nới rộng bbox chữ theo chiều dọc: dấu tiếng Việt (ư, ơ, ă, ẫ, ...) có thể
    # lồi ra ngoài bbox chữ cái báo cáo bởi get_text() một chút.
    pad = 3
    text_rects = [
        fitz.Rect(span["bbox"]) + (0, -pad, 0, pad)
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    ]
    for dr in page.get_drawings():
        rect = fitz.Rect(dr.get("rect"))
        if not _is_ghost_fill(dr.get("fill")) or rect.is_empty:
            continue
        off_page = rect.y0 < 0 or rect.y1 > page_h
        if off_page or not any(rect.intersects(tr) for tr in text_rects):
            page.draw_rect(rect, color=None, fill=(1, 1, 1), overlay=True)


def add_page_numbers_and_compress(doc: fitz.Document, tmp_path: Path) -> int:
    n_pages = doc.page_count
    calibri = str(FONTS_DIR / "calibri.ttf")
    # page.clean_contents() (cần để dọn nền "ma", xem _erase_ghost_backgrounds)
    # không gộp đúng thứ tự content stream nếu chạy thẳng trên Document đang ở
    # trong bộ nhớ do write_with_links() tạo ra - phải lưu ra file rồi mở lại
    # thì clean_contents() mới gộp đúng.
    doc.save(tmp_path)
    doc.close()
    doc = fitz.open(tmp_path)
    for i, page in enumerate(doc, start=1):
        _erase_ghost_backgrounds(page)
        rect = page.rect
        text = f"Trang {i} / {n_pages}"
        page.insert_text(
            (rect.width / 2 - 25, rect.height - 18),
            text,
            fontsize=8,
            fontname="VNSans",
            fontfile=calibri,
            color=(0.4, 0.4, 0.4),
        )
    # fitz.Story nhúng ảnh PNG dạng thô (không nén) -> PDF có thể nặng vài chục MB;
    # lưu lại có nén để dưới giới hạn 10MB của repo (CLAUDE.md).
    doc.save(OUT_PDF, garbage=4, deflate=True, deflate_images=True, deflate_fonts=True)
    doc.close()
    tmp_path.unlink()
    return n_pages


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    html = build_html()
    doc = render_pdf(html)
    tmp_path = OUT_PDF.with_suffix(".tmp.pdf")
    n_pages = add_page_numbers_and_compress(doc, tmp_path)
    size_mb = OUT_PDF.stat().st_size / 1e6
    print(f"Đã xuất {OUT_PDF.relative_to(ROOT)} ({n_pages} trang, {size_mb:.2f} MB).")


if __name__ == "__main__":
    main()
