"""PDF extraction with Gemini-assisted OCR for image-only pages."""

from __future__ import annotations

from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfReader, PdfWriter

from gemini_llm import ocr_pdf_page


def load_pdf(
    content: bytes,
    filename: str,
    *,
    api_key: str | None = None,
    max_pages: int = 500,
    max_ocr_pages: int = 100,
    max_ocr_page_mb: int = 12,
) -> tuple[list[Document], int, str]:
    """Extract text page by page and use Gemini for pages with no text layer."""
    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise ValueError("This PDF is password-protected. Remove its password before uploading.")
            except NotImplementedError as error:
                raise ValueError("This PDF uses encryption that Papertrail cannot read.") from error
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Could not read this PDF: {error}") from error

    page_count = len(reader.pages)
    if not page_count:
        raise ValueError("This PDF has no readable pages.")
    if page_count > max_pages:
        raise ValueError(f"This PDF has {page_count} pages; the limit is {max_pages:,}.")

    extracted: list[tuple[int, str]] = []
    ocr_page_numbers: list[int] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if len(text) < 40:
            ocr_page_numbers.append(page_number)
        extracted.append((page_number, text))

    if len(ocr_page_numbers) > max_ocr_pages:
        raise ValueError(
            f"This PDF has {len(ocr_page_numbers)} pages that need OCR; the configured limit is "
            f"{max_ocr_pages}. Raise MAX_OCR_PAGES to process more pages."
        )

    documents: list[Document] = []
    for page_number, text in extracted:
        if len(text) < 40:
            writer = PdfWriter()
            writer.add_page(reader.pages[page_number - 1])
            page_buffer = BytesIO()
            writer.write(page_buffer)
            if len(page_buffer.getvalue()) > max_ocr_page_mb * 1024 * 1024:
                raise ValueError(
                    f"PDF page {page_number} is too large to send for OCR "
                    f"(limit: {max_ocr_page_mb} MB per page)."
                )
            try:
                text = ocr_pdf_page(
                    page_buffer.getvalue(),
                    f"{filename} (page {page_number})",
                    api_key=api_key,
                )
            except Exception as error:
                raise RuntimeError(
                    f"OCR could not process PDF page {page_number}. Check GEMINI_API_KEY and API quota: {error}"
                ) from error
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "source_type": "pdf",
                        "page": page_number - 1,
                        "location_label": f"Page {page_number}",
                    },
                )
            )
    if not documents:
        raise ValueError("No readable text was found in this PDF, including OCR results.")
    return documents, page_count, "\n\n".join(document.page_content for document in documents)
