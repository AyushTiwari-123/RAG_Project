#load pdf 
#split into chunks 
#create the embeddings 
#store into chroma 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma 
from embeddings import create_embeddings
from document_loaders import load_pdf
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv()

pdf_path = Path("document_loaders/samples/deeplearning.pdf")
docs, _, _ = load_pdf(
    pdf_path.read_bytes(),
    pdf_path.name,
    api_key=os.getenv("GEMINI_API_KEY"),
    max_pages=int(os.getenv("MAX_PDF_PAGES", "500")),
    max_ocr_pages=int(os.getenv("MAX_OCR_PAGES", "100")),
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = splitter.split_documents(docs)

embedding_model = create_embeddings()

vectorstore = Chroma.from_documents(
    documents= chunks,
    embedding=embedding_model,
    persist_directory="chroma_local"
)
