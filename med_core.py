# med_core.py
import os
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
from operator import itemgetter

# LangChain components
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

load_dotenv()


# ✅ Load all text docs
def load_docs(folder: str = "data"):
    """Load all .txt medical text files from the data folder."""
    docs = []
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Data folder not found: {folder}")
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith(".txt"):
            path = os.path.join(folder, fname)
            loader = TextLoader(path, encoding="utf-8")
            docs.extend(loader.load())
    return docs


# ✅ Build FAISS vectorstore
def build_vectorstore(docs, persist_dir: str = "vectorstore"):
    """Split documents, create embeddings, and save FAISS index."""
    if not docs:
        raise ValueError("No documents provided to build_vectorstore().")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    splits = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Build FAISS index
    vectordb = FAISS.from_documents(splits, embeddings)

    # Persist index and metadata
    vectordb.save_local(persist_dir)
    return vectordb


# ✅ Load persisted FAISS vectorstore
def load_persisted_vectorstore(persist_dir: str = "vectorstore"):
    """Load an existing FAISS vectorstore."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    index_path = os.path.join(persist_dir, "index.faiss")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"No FAISS index found in {persist_dir}")
    vectordb = FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)
    return vectordb


# ✅ Core RAG chain
def get_rag_chain(vectordb):
    """Retrieval-Augmented Generation (RAG) chain with proper source tracking."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_template(
        "You are a medical expert. Use the following verified context to answer clearly and safely:\n\n"
        "{context}\n\nQuestion: {question}"
    )

    def combine_docs(docs):
        """Merge text chunks into one context string."""
        if not docs:
            return ""
        return "\n\n".join(getattr(d, "page_content", "") for d in docs)

    def retrieve_with_context(inputs):
        """Retrieve relevant docs and prepare combined context."""
        question = inputs["question"]
        docs = retriever.invoke(question)
        context = combine_docs(docs)
        return {"context": context, "question": question, "source_documents": docs}

    def generate_answer(inputs):
        """Generate final answer using LLM."""
        formatted_prompt = prompt.format(**inputs)
        response = llm.invoke(formatted_prompt)
        return {
            "answer": getattr(response, "content", str(response)),
            "source_documents": inputs.get("source_documents", []),
        }

    def rag_pipeline(inputs):
        data = retrieve_with_context(inputs)
        result = generate_answer(data)
        return result

    return RunnableLambda(rag_pipeline)


# ✅ Confidence Scoring
def compute_confidence(query_vec, doc_vec):
    """Compute a simple cosine-similarity-based confidence score (0–100)."""
    if not query_vec or not doc_vec:
        return 0.0
    sim = cosine_similarity([query_vec], [doc_vec])[0][0]
    return round(float(sim) * 100, 2)








