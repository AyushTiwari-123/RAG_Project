"""Text extraction for document formats supported by Papertrail."""

from __future__ import annotations

import csv
import io
import posixpath
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from langchain_core.documents import Document


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _xml_member(archive: zipfile.ZipFile, name: str) -> ET.Element:
    try:
        return ET.fromstring(archive.read(name))
    except KeyError as error:
        raise ValueError("This office document is missing required content.") from error


def _check_office_archive(archive: zipfile.ZipFile) -> None:
    if len(archive.infolist()) > 10_000 or sum(item.file_size for item in archive.infolist()) > 100 * 1024 * 1024:
        raise ValueError("This office document expands beyond the supported size limit.")


def _extract_docx(content: bytes, metadata: dict) -> list[Document]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        _check_office_archive(archive)
        root = _xml_member(archive, "word/document.xml")
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(f"{ns}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{ns}t")).strip()
        if text:
            paragraphs.append(text)
    if not paragraphs:
        raise ValueError("No readable text was found in this Word document.")
    return [Document(page_content="\n".join(paragraphs), metadata={**metadata, "location_label": "Word document"})]


def _extract_pptx(content: bytes, metadata: dict) -> list[Document]:
    rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    pres_ns = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    drawing_ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        _check_office_archive(archive)
        presentation = _xml_member(archive, "ppt/presentation.xml")
        relationships = _xml_member(archive, "ppt/_rels/presentation.xml.rels")
        targets = {
            relation.get("Id"): relation.get("Target", "")
            for relation in relationships.findall(f"{rel_ns}Relationship")
        }
        documents = []
        slide_ids = presentation.find(f"{pres_ns}sldIdLst")
        if slide_ids is None:
            raise ValueError("This presentation has no readable slides.")
        for slide_number, slide_id in enumerate(slide_ids, start=1):
            relationship_id = slide_id.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            target = targets.get(relationship_id)
            if not target:
                continue
            slide_path = posixpath.normpath(
                target.lstrip("/") if target.startswith("/") else posixpath.join("ppt", target)
            )
            slide = _xml_member(archive, slide_path)
            paragraphs = []
            for paragraph in slide.iter(f"{drawing_ns}p"):
                text = "".join(node.text or "" for node in paragraph.iter(f"{drawing_ns}t")).strip()
                if text:
                    paragraphs.append(text)
            if paragraphs:
                documents.append(
                    Document(
                        page_content="\n".join(paragraphs),
                        metadata={**metadata, "page": slide_number - 1, "location_label": f"Slide {slide_number}"},
                    )
                )
    if not documents:
        raise ValueError("No readable slide text was found in this presentation.")
    return documents


def _extract_xlsx(content: bytes, metadata: dict) -> list[Document]:
    main_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    office_rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        _check_office_archive(archive)
        workbook = _xml_member(archive, "xl/workbook.xml")
        relationships = _xml_member(archive, "xl/_rels/workbook.xml.rels")
        targets = {
            relation.get("Id"): relation.get("Target", "")
            for relation in relationships.findall(f"{rel_ns}Relationship")
        }
        shared_strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared_root = _xml_member(archive, "xl/sharedStrings.xml")
            shared_strings = [
                "".join(text.text or "" for text in item.iter(f"{main_ns}t"))
                for item in shared_root.findall(f"{main_ns}si")
            ]

        documents = []
        sheets = workbook.find(f"{main_ns}sheets")
        if sheets is None:
            raise ValueError("This spreadsheet has no readable worksheets.")
        for sheet_number, sheet_info in enumerate(sheets.findall(f"{main_ns}sheet"), start=1):
            target = targets.get(sheet_info.get(f"{office_rel_ns}id"))
            if not target:
                continue
            sheet_path = posixpath.normpath(
                target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
            )
            sheet = _xml_member(archive, sheet_path)
            rows = []
            for row in sheet.iter(f"{main_ns}row"):
                values = []
                for cell in row.findall(f"{main_ns}c"):
                    value_node = cell.find(f"{main_ns}v")
                    value = value_node.text if value_node is not None and value_node.text else ""
                    if cell.get("t") == "s" and value:
                        try:
                            value = shared_strings[int(value)]
                        except (ValueError, IndexError):
                            value = ""
                    elif cell.get("t") == "inlineStr":
                        inline = cell.find(f"{main_ns}is")
                        value = "".join(text.text or "" for text in inline.iter(f"{main_ns}t")) if inline is not None else ""
                    values.append(value)
                if any(values):
                    rows.append(" | ".join(values))
            if rows:
                documents.append(
                    Document(
                        page_content="\n".join(rows),
                        metadata={
                            **metadata,
                            "page": sheet_number - 1,
                            "location_label": f"Sheet: {sheet_info.get('name', f'Worksheet {sheet_number}')}",
                        },
                    )
                )
    if not documents:
        raise ValueError("No readable cell values were found in this spreadsheet.")
    return documents


def extract_text_document(filename: str, content: bytes, kind: str) -> list[Document]:
    """Extract readable text and location metadata from non-PDF documents."""
    suffix = Path(filename).suffix.lower()
    metadata = {"source": filename, "source_type": kind, "page": 0}

    if suffix == ".docx":
        documents = _extract_docx(content, metadata)
    elif suffix == ".pptx":
        documents = _extract_pptx(content, metadata)
    elif suffix == ".csv":
        text_stream = io.StringIO(_decode_text(content))
        rows = csv.reader(text_stream)
        text = "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
        metadata["location_label"] = "CSV row"
        documents = [Document(page_content=text, metadata=metadata)]
    elif suffix == ".xlsx":
        documents = _extract_xlsx(content, metadata)
    else:
        text = _decode_text(content)
        metadata["location_label"] = "Text file"
        documents = [Document(page_content=text, metadata=metadata)]

    documents = [document for document in documents if document.page_content.strip()]
    if not documents:
        raise ValueError("No readable text was found in this file.")
    if sum(len(document.page_content) for document in documents) > 2_000_000:
        raise ValueError("This document contains too much extracted text (2 MB maximum).")
    return documents
