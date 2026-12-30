from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma

from embeddings import create_embeddings
from gemini_llm import answer_with_gemini

load_dotenv()

vectorstore = Chroma(
    persist_directory="chroma_local",
    embedding_function=create_embeddings(),
)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
)

print("RAG system ready. Enter 0 to exit.")
while True:
    query = input("You: ")
    if query == "0":
        break

    docs = retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)
    try:
        print(f"\nAI: {answer_with_gemini(context, query)}")
    except Exception:
        print("\nGemini API is unavailable. Matching document passages:")
        for doc in docs:
            print(f"\n{doc.page_content}")
