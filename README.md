# Papertrail

Papertrail is a Streamlit RAG app for asking grounded questions across several files and public webpages in one workspace. It supports PDF, TXT, Markdown, CSV, XLSX, DOCX, PPTX, images, audio, and video. Each source gets its own persistent local Chroma index. Retrieval combines exact keyword matching with local vector similarity; Gemini writes answers and suggests questions to get started.

## Run it locally

Use Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Add your `GEMINI_API_KEY` to `.env`, then start the app:

```bash
streamlit run app.py
```

You can also provide `GEMINI_API_KEY` as an environment variable or in Streamlit secrets. Keep the key private and do not commit `.env` or `secrets.toml`.

## Use the app

1. Choose a source type in the sidebar and add one or more files. To add a webpage, enter a public HTTP/HTTPS URL. A URL loads one page; it does not crawl the whole site.
2. Select several sources in **Ask across these sources** to include them in one conversation.
3. Papertrail extracts content, builds separate indexes, and shows summaries with suggested questions.
4. Ask a question or click a suggestion. Answers include passages and source names with page, slide, or sheet labels.
5. Use **Re-index source** after a webpage changes or when you want to rebuild an index. **Remove source** deletes its index and saved upload from this app host.

Scanned or image-only PDF pages use Gemini OCR page by page; the default limit is 100 pages requiring OCR in one PDF. This requires a Gemini API key and may consume API quota. PDF uploads are limited to 25 MB and each OCR page to 12 MB by default. Website ingestion extracts readable text from one public HTML/text page; sign-in pages and pages that require JavaScript to render may not work. Website fetches are limited to 5 MB and standard HTTP/HTTPS ports. Image/audio/video analysis uses Gemini and is limited to 12 MB per file by default; the original media is sent to Gemini. Text and office document uploads are parsed locally. Configure limits with `MAX_UPLOAD_MB`, `MAX_MEDIA_MB`, `MAX_PDF_PAGES`, and `MAX_OCR_PAGES`.

## Deployment and data handling

Set `GEMINI_API_KEY` and any desired configuration as host environment variables. Set `RAG_DATABASE_DIR` to a writable persistent volume so indexes survive restarts. Hosts with an ephemeral filesystem will lose indexes when the instance is replaced; users can upload and index the PDF again.

The source text, original uploads, and indexes are stored on the app host in the workspace directory. Gemini receives a text excerpt to make the overview and question ideas; for images, audio, video, and scanned PDF pages it receives the original media/page for analysis. Questions and retrieved passages are sent to Gemini for answers. Review your API account's data and quota terms before uploading private or sensitive material.

This repository stores a local workspace catalog and supports multiple sources within that workspace. It does not provide user accounts or isolate data among different people sharing one deployment. Before public or sensitive use, add authentication, per-user quotas and storage, request limits, retention controls, monitoring, and managed persistent storage. Streamlit session state is not a durable shared chat history.

All ingestion modules are grouped in [`document_loaders/`](document_loaders/), with sample scripts and PDFs under its `examples/` and `samples/` folders.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | Gemini Developer API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini generation model |
| `RAG_DATABASE_DIR` | `chroma_uploads` | Persistent Chroma index directory |
| `MAX_UPLOAD_MB` | `25` | Maximum document file size |
| `MAX_MEDIA_MB` | `12` | Maximum image, audio, or video size sent to Gemini |
| `MAX_PDF_PAGES` | `500` | Maximum PDF page count |
| `MAX_OCR_PAGES` | `100` | Maximum pages per PDF sent for OCR |
| `CHUNK_SIZE` | `1000` | Text chunk size |
| `CHUNK_OVERLAP` | `180` | Text overlap between chunks |
# RAG_Project
# RAG_Project
