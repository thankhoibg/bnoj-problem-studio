from __future__ import annotations

import base64
from dataclasses import dataclass


MAX_IMAGES = 12
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # API cho phép 32 MiB/ảnh; giữ thấp để request nhẹ.
ACCEPTED_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "gif"]


@dataclass(frozen=True)
class ProblemImage:
    data: bytes
    mime: str
    name: str = "image"
    # Lớp chữ của trang PDF (nếu có). Chữ số chính xác nhưng công thức/chỉ số trên có thể bị hỏng
    # (10^5 thành ký tự lạ) và bảng bị trộn cột, nên chỉ dùng làm bằng chứng phụ khi đối chiếu.
    text: str = ""

    def data_url(self) -> str:
        return f"data:{self.mime};base64,{base64.b64encode(self.data).decode('ascii')}"


def sniff_mime(data: bytes) -> str | None:
    """Nhận diện định dạng theo nội dung file (giống cách API DeepSeek kiểm tra)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def load_image(data: bytes, name: str = "image") -> ProblemImage:
    if not data:
        raise ValueError(f"Ảnh {name} rỗng.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Ảnh {name} vượt quá {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    mime = sniff_mime(data)
    if mime is None:
        raise ValueError(f"Ảnh {name} không phải PNG/JPEG/WebP/GIF hợp lệ.")
    return ProblemImage(data=data, mime=mime, name=name)


def validate_images(images: list[ProblemImage]) -> list[ProblemImage]:
    if len(images) > MAX_IMAGES:
        raise ValueError(
            f"Mỗi bài chỉ gửi tối đa {MAX_IMAGES} trang/ảnh (đang có {len(images)}). "
            "Đề nhiều bài hãy dùng chế độ 'Nhiều bài cùng lúc'."
        )
    return images


def image_parts(images: list[ProblemImage]) -> list[dict]:
    """Content parts dạng OpenAI Chat Completions mà DeepSeek chấp nhận."""
    return [
        {"type": "image_url", "image_url": {"url": image.data_url()}}
        for image in images
    ]


# ---- Tài liệu nhiều bài (PDF hoặc nhiều ảnh) ----

MAX_DOCUMENT_PAGES = 40
MAX_PDF_BYTES = 50 * 1024 * 1024
DOCUMENT_EXTENSIONS = ["pdf", *ACCEPTED_EXTENSIONS]
# API DeepSeek thu nhỏ ảnh về khoảng 1300x1300 điểm ảnh; render lớn hơn chỉ làm request nặng thêm.
PDF_RENDER_LONG_SIDE = 1600
MAX_PAGE_TEXT = 8000


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def render_pdf(data: bytes, name: str = "document.pdf") -> list[ProblemImage]:
    """Render mỗi trang PDF thành một ảnh JPEG để gửi cho model đọc ảnh."""
    import io

    import pypdfium2 as pdfium

    if len(data) > MAX_PDF_BYTES:
        raise ValueError(f"File {name} vượt quá {MAX_PDF_BYTES // (1024 * 1024)} MB.")
    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as exc:  # pdfium ném PdfiumError với file hỏng/có mật khẩu
        raise ValueError(f"Không mở được PDF {name} (file hỏng hoặc có mật khẩu).") from exc
    try:
        if len(pdf) > MAX_DOCUMENT_PAGES:
            raise ValueError(f"PDF {name} có {len(pdf)} trang, tối đa {MAX_DOCUMENT_PAGES} trang.")
        pages: list[ProblemImage] = []
        for index in range(len(pdf)):
            page = pdf[index]
            try:
                width, height = page.get_size()
                scale = min(3.0, PDF_RENDER_LONG_SIDE / max(width, height, 1))
                image = page.render(scale=scale).to_pil().convert("RGB")
                text = _page_text(page)
            finally:
                page.close()
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85, optimize=True)
            pages.append(ProblemImage(buffer.getvalue(), "image/jpeg", f"{name} · trang {index + 1}", text))
        return pages
    finally:
        pdf.close()


def _page_text(page) -> str:
    try:
        textpage = page.get_textpage()
        try:
            return textpage.get_text_bounded()[:MAX_PAGE_TEXT].strip()
        finally:
            textpage.close()
    except Exception:  # PDF scan không có lớp chữ hoặc lỗi trích: bỏ qua
        return ""


def load_document(files: list[tuple[str, bytes]]) -> list[ProblemImage]:
    """Gộp các file PDF/ảnh theo thứ tự tải lên thành danh sách trang đánh số từ 1."""
    pages: list[ProblemImage] = []
    for name, data in files:
        if is_pdf(data):
            pages.extend(render_pdf(data, name))
        else:
            pages.append(load_image(data, name))
        if len(pages) > MAX_DOCUMENT_PAGES:
            raise ValueError(f"Tài liệu vượt quá {MAX_DOCUMENT_PAGES} trang/ảnh.")
    if not pages:
        raise ValueError("Hãy tải lên ít nhất một file PDF hoặc ảnh.")
    return pages


# Tải nhiều đề cùng lúc: mỗi file tối đa MAX_DOCUMENT_PAGES trang, tổng tối đa MAX_BATCH_PAGES.
MAX_BATCH_PAGES = 120
MAX_BATCH_FILES = 30


def load_files(files: list[tuple[str, bytes]]) -> list[tuple[str, list[ProblemImage]]]:
    """Đọc từng file riêng (PDF → các trang, ảnh → 1 trang), giữ nguyên ranh giới giữa các file."""
    if not files:
        raise ValueError("Hãy tải lên ít nhất một file PDF hoặc ảnh.")
    if len(files) > MAX_BATCH_FILES:
        raise ValueError(f"Chỉ tải tối đa {MAX_BATCH_FILES} file mỗi lần.")
    groups: list[tuple[str, list[ProblemImage]]] = []
    total = 0
    for name, data in files:
        pages = render_pdf(data, name) if is_pdf(data) else [load_image(data, name)]
        total += len(pages)
        if total > MAX_BATCH_PAGES:
            raise ValueError(f"Tổng số trang/ảnh vượt quá {MAX_BATCH_PAGES}.")
        groups.append((name, pages))
    return groups
