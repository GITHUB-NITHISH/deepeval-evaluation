# agents/rag/legal_rag_agent.py

import os
from pathlib import Path

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader

from deepeval.integrations.langchain import CallbackHandler

load_dotenv()

BASE_DIR = Path(__file__).parent
DOCUMENT_DIR = BASE_DIR
VECTOR_DIR = BASE_DIR / "chroma_db"

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv(
    "LEGAL_EMBEDDING_MODEL", "text-embedding-3-small"
)

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=0,
    max_tokens=400
)

vectorstore = None



def load_legal_documents():
    documents = []

    for file_path in DOCUMENT_DIR.rglob("*"):

        # Do not scan the vector database
        if VECTOR_DIR in file_path.parents:
            continue

        if file_path.suffix.lower() == ".pdf":
            documents.extend(PyPDFLoader(str(file_path)).load())

        elif file_path.suffix.lower() == ".txt":
            documents.extend(TextLoader(str(file_path)).load())

    return documents



def build_legal_index():
    documents = load_legal_documents()

    if not documents:
        raise ValueError(f"No PDF or TXT documents found in {DOCUMENT_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    global vectorstore

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTOR_DIR),
        collection_name="legal_documents"
    )

    print(f"Indexed {len(chunks)} legal document chunks.")


def get_vectorstore():
    global vectorstore

    if vectorstore is None:
        if not VECTOR_DIR.exists():
            raise RuntimeError(
                "Index not found. Run: python legal_rag_agent.py --index"
            )

        vectorstore = Chroma(
            persist_directory=str(VECTOR_DIR),
            embedding_function=embeddings,
            collection_name="legal_documents"
        )

    return vectorstore


def ask_legal_question(question: str):
    retrieved_context = []

    @tool
    def search_legal_documents(query: str) -> str:
        """Search uploaded legal documents for relevant clauses and evidence."""

        docs = get_vectorstore().similarity_search(query, k=3)

        retrieved_context.extend([
            doc.page_content for doc in docs
        ])

        if not docs:
            return "No relevant legal documents were found."

        return "\n\n".join(
            f"Source: {doc.metadata.get('source', 'Unknown')}\n"
            f"Page: {doc.metadata.get('page', 'N/A')}\n"
            f"Content: {doc.page_content}"
            for doc in docs
        )

    agent = create_agent(
        model=llm,
        tools=[search_legal_documents],
        system_prompt="""
        You are a Legal Document Research Assistant.

        Rules:
        1. Answer using only the uploaded legal documents.
        2. Search the documents before answering legal questions.
        3. Identify relevant clauses and document sources.
        4. If evidence is unavailable, clearly say so.
        5. Never invent clauses, laws, dates, or citations.
        6. Distinguish document text from your explanation.
        7. Do not present your response as legal advice.
        """
    )

    callback = CallbackHandler()

    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"callbacks": [callback]}
    )

    answer = result["messages"][-1].content

    return {
        "question": question,
        "answer": answer,
        "retrieval_context": retrieved_context
    }


if __name__ == "__main__":
    import sys

    if "--index" in sys.argv:
        build_legal_index()
    else:
        question = input("Ask a legal document question: ")
        result = ask_legal_question(question)

        print("\nANSWER:\n")
        print(result["answer"])

        print("\nSOURCES RETRIEVED:")
        for context in result["retrieval_context"]:
            print("-", context[:200])
