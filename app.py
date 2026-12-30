"""Papertrail: grounded chat over multiple uploaded sources."""
from __future__ import annotations

import hashlib
import html
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_loaders import analyze_media, extract_text_document, load_pdf, load_public_webpage
from embeddings import create_embeddings
from gemini_llm import answer_with_gemini, suggest_questions_with_gemini
from retrieval import hybrid_search_many
from workspace import load_sources, original_path, save_sources, source_label

load_dotenv()
APP_NAME = "Papertrail"
DATABASE_ROOT = Path(os.getenv("RAG_DATABASE_DIR", "chroma_uploads"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_MEDIA_MB = int(os.getenv("MAX_MEDIA_MB", "12"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "500"))
MAX_OCR_PAGES = int(os.getenv("MAX_OCR_PAGES", "100"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
SOURCE_TYPES = {
    "PDF document": ["pdf"], "Text / Markdown": ["txt", "md", "markdown"],
    "Word document": ["docx"], "Presentation": ["pptx"], "CSV spreadsheet": ["csv"],
    "Excel spreadsheet": ["xlsx"], "Image": ["png", "jpg", "jpeg", "webp"],
    "Audio": ["mp3", "wav", "m4a", "aac", "flac", "ogg", "opus"],
    "Video": ["mp4", "mov", "webm"], "Website URL": [],
}
MEDIA_KINDS = {"Image", "Audio", "Video"}


def api_key() -> str | None:
    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def source_id_for(kind: str, content: bytes) -> str:
    identity = content if kind == "PDF document" else kind.encode() + b"\0" + content
    return hashlib.sha256(identity).hexdigest()


def db_path(source_id: str) -> Path:
    return DATABASE_ROOT / source_id


def index_documents(documents: list[Document], source_id: str, *, replace: bool = False) -> int:
    DATABASE_ROOT.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".indexing-", dir=DATABASE_ROOT))
    backup = None
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True)
        chunks = [chunk for chunk in splitter.split_documents(documents) if chunk.page_content.strip()]
        if not chunks:
            raise ValueError("No readable text was found in this source.")
        Chroma.from_documents(chunks, create_embeddings(), persist_directory=str(staging), collection_name="langchain")
        destination = db_path(source_id)
        if destination.exists():
            if not replace:
                shutil.rmtree(staging)
                return len(chunks)
            backup = DATABASE_ROOT / f".replaced-{source_id}"
            if backup.exists():
                shutil.rmtree(backup)
            destination.rename(backup)
        staging.rename(destination)
        if backup:
            shutil.rmtree(backup, ignore_errors=True)
        return len(chunks)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if backup and backup.exists() and not db_path(source_id).exists():
            backup.rename(db_path(source_id))
        raise


def fallback_guide(text: str, name: str) -> dict:
    return {"summary": " ".join(text.split())[:700] or f"Ready to answer questions about {name}.",
            "questions": ["What are the main ideas in this source?", "Can you summarize the important details?",
                          "What evidence or examples does it include?", "What should I ask next?"]}


def make_guide(text: str, name: str) -> dict:
    try:
        result = suggest_questions_with_gemini(text, name, api_key=api_key())
    except Exception:
        result = {}
    defaults = fallback_guide(text, name)
    return {"summary": result.get("summary") or defaults["summary"],
            "questions": result.get("questions") or defaults["questions"]}


def save_guide(source_id: str, guide: dict) -> None:
    (db_path(source_id) / "guide.json").write_text(json.dumps(guide, ensure_ascii=False, indent=2), encoding="utf-8")


def ingest_file(kind: str, name: str, content: bytes, source_id: str, *, replace: bool = False) -> dict:
    if kind == "PDF document":
        documents, page_count, text = load_pdf(content, name, api_key=api_key(), max_pages=MAX_PDF_PAGES, max_ocr_pages=MAX_OCR_PAGES)
        media_guide = None
    elif kind in MEDIA_KINDS:
        analysis = analyze_media(content, name, kind, api_key=api_key())
        text = analysis["searchable_text"]
        page_count = 1
        media_guide = {"summary": analysis["summary"], "questions": analysis["questions"]}
        documents = [Document(page_content=text, metadata={"source": name, "source_type": kind.lower(), "location_label": f"{kind} analysis", "page": 0})]
    else:
        documents = extract_text_document(name, content, kind.lower())
        for document in documents:
            document.metadata.setdefault("source", name)
        text = "\n\n".join(doc.page_content for doc in documents)
        page_count = len({doc.metadata.get("page", 0) for doc in documents}) or 1
        media_guide = None
    chunk_count = index_documents(documents, source_id, replace=replace)
    guide = media_guide if media_guide and media_guide.get("summary") and media_guide.get("questions") else make_guide(text, name)
    save_guide(source_id, guide)
    return {"pages": page_count, "chunks": chunk_count, "summary": guide["summary"], "questions": guide["questions"]}


def persist_original(source_id: str, name: str, content: bytes) -> None:
    original_path(DATABASE_ROOT, source_id, Path(name).suffix).write_bytes(content)


def add_file(kind: str, name: str, content: bytes, sources: list[dict]) -> str | None:
    source_id = source_id_for(kind, content)
    if any(source.get("id") == source_id for source in sources):
        return f"{name} is already in this workspace."
    info = ingest_file(kind, name, content, source_id)
    persist_original(source_id, name, content)
    sources.append({"id": source_id, "name": name, "kind": kind, **info,
                    "extension": Path(name).suffix.lower(), "added_at": datetime.now(timezone.utc).isoformat()})
    return None


def add_webpage(page: dict, sources: list[dict]) -> str | None:
    identity = (page["url"] + "\0" + page["text"]).encode()
    source_id = source_id_for("Website URL", identity)
    if any(source.get("id") == source_id for source in sources):
        return "This webpage is already in the workspace."
    document = Document(page_content=page["text"], metadata={"source": page["url"], "source_type": "webpage",
                        "title": page["title"], "location_label": "Webpage", "page": 0})
    chunks = index_documents([document], source_id)
    guide = make_guide(page["text"], page["title"])
    save_guide(source_id, guide)
    original_path(DATABASE_ROOT, source_id, ".txt").write_text(page["text"], encoding="utf-8")
    sources.append({"id": source_id, "name": page["title"], "kind": "Website URL", "url": page["url"],
                    "pages": 1, "chunks": chunks, "summary": guide["summary"], "questions": guide["questions"],
                    "extension": ".txt", "added_at": datetime.now(timezone.utc).isoformat()})
    return None


def delete_source(source_id: str, sources: list[dict]) -> list[dict]:
    updated = [source for source in sources if source.get("id") != source_id]
    if len(updated) == len(sources):
        return sources
    shutil.rmtree(db_path(source_id), ignore_errors=True)
    originals = DATABASE_ROOT / "originals"
    if originals.exists():
        for candidate in originals.glob(f"{source_id}.*"):
            candidate.unlink(missing_ok=True)
    return updated


def reindex(source: dict) -> None:
    source_id = source["id"]
    if source["kind"] == "Website URL":
        page = load_public_webpage(source["url"])
        documents = [Document(page_content=page["text"], metadata={"source": page["url"], "source_type": "webpage",
                     "title": page["title"], "location_label": "Webpage", "page": 0})]
        source["url"], source["name"] = page["url"], page["title"]
        text, page_count = page["text"], 1
        original_path(DATABASE_ROOT, source_id, ".txt").write_text(text, encoding="utf-8")
        chunks = index_documents(documents, source_id, replace=True)
        guide = make_guide(text, source["name"])
        save_guide(source_id, guide)
        source.update(pages=page_count, chunks=chunks, summary=guide["summary"], questions=guide["questions"])
        return
    path = original_path(DATABASE_ROOT, source_id, source.get("extension", ".bin"))
    if not path.exists():
        raise ValueError("Original upload is missing. Upload this source again before re-indexing.")
    info = ingest_file(source["kind"], source["name"], path.read_bytes(), source_id, replace=True)
    source.update(info, indexed_at=datetime.now(timezone.utc).isoformat())


def render_sources(passages: list[dict]) -> None:
    if not passages:
        return
    with st.expander(f"Sources · {len(passages)} passages"):
        for passage in passages:
            if passage.get("source_type") == "webpage":
                st.link_button(passage.get("title") or passage["source_name"], passage["source"])
            else:
                st.markdown(f"**{passage.get('location_label') or 'Source'}** · {passage['source_name']}")
            st.caption(passage["text"])


st.set_page_config(page_title=f"{APP_NAME} · Chat with your sources", page_icon="📄", layout="wide")
st.markdown("""<style>
/* Keep the app readable even when the device or browser prefers dark mode. */
:root{color-scheme:light}
.stApp{background:#f6f7fb;color:#18223b}
[data-testid="stHeader"]{background:#f6f7fb}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e8eaf0}
.stApp p,.stApp label,.stApp li,.stApp [data-testid="stMarkdownContainer"]{color:#26334d}
.stApp [data-testid="stCaptionContainer"]{color:#526078}
.hero{padding:1.5rem 1.7rem;border:1px solid #e6e9f2;border-radius:18px;background:#fff;margin-bottom:1rem}
.hero-kicker{color:#4359a8;font-size:.78rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.hero h1{color:#18223b;font-size:2rem;margin:.1rem 0}.hero p{color:#46536d;margin:.4rem 0 0}
.doc-card{padding:1rem;border:1px solid #dce1ec;border-radius:14px;background:#fff;color:#18223b}.doc-card b{color:#18223b}.doc-card hr{border-color:#dce1ec}
.stChatMessage{background:#fff;border:1px solid #dce1ec;border-radius:14px}
.stApp input,.stApp textarea,[data-baseweb="select"]>div{background:#fff!important;color:#18223b!important;border-color:#cbd3e1!important}
.stApp input::placeholder,.stApp textarea::placeholder{color:#68758c!important;opacity:1}
button[kind="secondary"]{color:#18223b}
footer{visibility:hidden}
div[data-testid="InputInstructions"]{display:none!important}
@media(max-width:640px){
  .stApp [data-testid="stMainBlockContainer"]{padding:1rem .8rem 5rem}
  .hero{padding:1.1rem;border-radius:14px}
  .hero h1{font-size:1.55rem;line-height:1.2}
  .hero p{font-size:.95rem;line-height:1.45}
  .doc-card{padding:.8rem;font-size:.95rem;overflow-wrap:anywhere}
  .stChatMessage{padding:.8rem}
}
</style><div class="hero"><div class="hero-kicker">Your reading and research workspace</div>
<h1>Chat with your sources</h1><p>Add files or webpages, combine them, and ask questions with citations.</p></div>""", unsafe_allow_html=True)

sources = load_sources(DATABASE_ROOT)
with st.sidebar:
    st.markdown("## 📄 Papertrail")
    st.caption("Build a workspace from documents, media, and webpages.")
    kind = st.selectbox("Add a source", list(SOURCE_TYPES), key="source_type")
    if kind == "Website URL":
        url = st.text_input("Public webpage URL", placeholder="https://example.com/article", key="webpage_url")
        add_web = st.button("Load and add webpage", type="primary", key="add_webpage_button")
        if add_web:
            try:
                with st.spinner("Reading and indexing webpage…"):
                    page = load_public_webpage(url)
                    webpage_id = source_id_for("Website URL", (page["url"] + "\0" + page["text"]).encode())
                    message = add_webpage(page, sources)
                    save_sources(DATABASE_ROOT, sources)
                    if message:
                        st.info(message)
                    if any(source["id"] == webpage_id for source in sources):
                        st.session_state.active_source_ids = [webpage_id]
                st.rerun()
            except Exception as error:
                st.error(f"Could not add webpage: {error}")
    else:
        uploads = st.file_uploader("Choose files", type=SOURCE_TYPES[kind], accept_multiple_files=True,
                                   key=f"upload_{kind}", help=f"{MAX_UPLOAD_MB} MB per document; {MAX_MEDIA_MB} MB per image/audio/video file.")
        if st.button("Add files to workspace", type="primary", disabled=not uploads):
            errors = []
            selected_ids = []
            with st.spinner("Analysing and indexing sources…"):
                for upload in uploads:
                    limit = MAX_MEDIA_MB if kind in MEDIA_KINDS else MAX_UPLOAD_MB
                    if len(upload.getvalue()) > limit * 1024 * 1024:
                        errors.append(f"{upload.name}: exceeds {limit} MB.")
                        continue
                    try:
                        content = upload.getvalue()
                        source_id = source_id_for(kind, content)
                        message = add_file(kind, upload.name, content, sources)
                        if message:
                            errors.append(message)
                        if any(source.get("id") == source_id for source in sources):
                            selected_ids.append(source_id)
                    except Exception as error:
                        errors.append(f"{upload.name}: {error}")
                save_sources(DATABASE_ROOT, sources)
                if selected_ids:
                    st.session_state.active_source_ids = selected_ids
            for error in errors:
                st.warning(error)
            st.rerun()
    st.divider()
    st.markdown("### Workspace sources")
    if not sources:
        st.caption("No sources added yet.")
    for source in list(sources):
        with st.expander(source["name"]):
            st.caption(f"{source['kind']} · {source.get('chunks', 0)} sections")
            if source.get("url"):
                st.caption(source["url"])
            if st.button("Re-index source", key=f"reindex_{source['id']}", use_container_width=True):
                try:
                    with st.spinner(f"Re-indexing {source['name']}…"):
                        reindex(source)
                        save_sources(DATABASE_ROOT, sources)
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not re-index source: {error}")
            if st.button("Remove source", key=f"remove_{source['id']}", use_container_width=True):
                sources = delete_source(source["id"], sources)
                save_sources(DATABASE_ROOT, sources)
                st.session_state.active_source_ids = [sid for sid in st.session_state.get("active_source_ids", []) if sid != source["id"]]
                st.rerun()
    st.divider()
    st.caption("Text is indexed on this host. Gemini receives questions and retrieved passages; media files and scanned PDF pages are sent for analysis or OCR.")

if not sources:
    st.info("Add one or more files or a public webpage from the sidebar to start a workspace.")
    st.stop()

labels = {source["id"]: source_label(source) for source in sources}
valid = set(labels)
if "active_source_ids" not in st.session_state:
    saved_selection = st.query_params.get("sources")
    if saved_selection is None:
        st.session_state.active_source_ids = []
    else:
        st.session_state.active_source_ids = [sid for sid in saved_selection.split(",") if sid in valid]
else:
    st.session_state.active_source_ids = [sid for sid in st.session_state.active_source_ids if sid in valid]
active_ids = st.multiselect("Ask across these sources", list(labels), format_func=lambda sid: labels[sid],
                            placeholder="Select sources to include", key="active_source_ids")
st.query_params["sources"] = ",".join(active_ids)
if not active_ids:
    st.warning("Select at least one source to continue.")
    st.stop()
active = [source for source in sources if source["id"] in active_ids]
if st.session_state.get("previous_active_ids") != active_ids:
    st.session_state.messages = []
    st.session_state.previous_active_ids = list(active_ids)

st.markdown(f"**Workspace ready · {len(active)} source(s)**")
cols = st.columns(min(3, len(active)))
for index, source in enumerate(active):
    with cols[index % len(cols)]:
        st.markdown(f'<div class="doc-card"><b>{html.escape(source["name"])}</b><br>{html.escape(source["kind"])}<hr>{html.escape(source.get("summary", ""))}</div>', unsafe_allow_html=True)
questions = []
for source in active:
    for prompt in source.get("questions", []):
        if prompt not in questions:
            questions.append(prompt)
questions = questions[:6]
if questions:
    st.markdown("### Try asking")
    cols = st.columns(min(3, len(questions)))
    for index, prompt in enumerate(questions):
        with cols[index % len(cols)]:
            if st.button(prompt, key=f"hint_{index}_{hashlib.sha1(prompt.encode()).hexdigest()[:8]}", use_container_width=True):
                st.session_state.pending_question = prompt
st.divider()
st.markdown("### Your conversation")
for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))
question = st.chat_input("Ask a question across your selected sources…")
question = st.session_state.pop("pending_question", None) or question
if question:
    st.session_state.setdefault("messages", []).append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching selected sources…"):
            passages = []
            try:
                stores = [(source["id"], source["name"], Chroma(persist_directory=str(db_path(source["id"])), embedding_function=create_embeddings(), collection_name="langchain")) for source in active if db_path(source["id"]).exists()]
                passages = hybrid_search_many(stores, question, limit=8)
                if not passages:
                    raise ValueError("No relevant passages were found in the selected sources.")
                prompt_context = []
                for index, passage in enumerate(passages, 1):
                    if passage.get("source_type") == "webpage":
                        citation = f"[Source {index} | {passage['source_name']} | webpage URL: {passage['source']}]"
                    else:
                        location = passage.get("location_label") or f"page {passage['page']}"
                        citation = f"[Source {index} | {passage['source_name']} | {location}]"
                    prompt_context.append(f"{citation}\n{passage['text']}")
                answer = answer_with_gemini("\n\n".join(prompt_context), question, api_key=api_key(), history=st.session_state.messages[:-1])
            except Exception as error:
                answer = f"I couldn't complete that answer. {error}"
            st.markdown(answer)
            render_sources(passages)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": passages})
