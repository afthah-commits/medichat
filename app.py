# app.py
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from med_core import (
    load_docs,
    build_vectorstore,
    get_rag_chain,
    compute_confidence,
    load_persisted_vectorstore,
)

# Load environment variables
load_dotenv()

# Streamlit setup
st.set_page_config(page_title="🩺 MediChat - Healthcare RAG Expert", layout="wide")
st.title("🩺 MediChat — Healthcare RAG Expert")

# Initialize session state
if "qa" not in st.session_state:
    st.session_state.qa = None
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Knowledge Base Management")

    if st.button("🧱 Build New FAISS Vectorstore"):
        st.info("Building FAISS embeddings... this may take a few seconds ⏳")
        try:
            docs = load_docs()
            vectordb = build_vectorstore(docs)
            st.session_state.vectordb = vectordb
            st.session_state.qa = get_rag_chain(vectordb)
            st.success("✅ FAISS knowledge base successfully built!")
        except Exception as e:
            st.error(f"❌ Error building vectorstore: {e}")

    if st.button("📂 Load Existing FAISS Vectorstore"):
        try:
            vectordb = load_persisted_vectorstore()
            st.session_state.vectordb = vectordb
            st.session_state.qa = get_rag_chain(vectordb)
            st.success("✅ Loaded saved FAISS knowledge base!")
        except FileNotFoundError:
            st.error("❌ No saved FAISS vectorstore found. Please build one first.")
        except Exception as e:
            st.error(f"⚠️ Failed to load FAISS vectorstore: {e}")

# Input box
st.markdown("### 💬 Ask a verified medical question")
query = st.text_input("Example: What are the WHO dengue treatment steps?")

# Query execution
if st.button("Search") and st.session_state.qa:
    with st.spinner("🔍 Retrieving verified medical information..."):
        try:
            # ✅ Always pass 'question' to the RAG chain
            result = st.session_state.qa.invoke({"question": query})
        except Exception as e:
            st.error(f"❌ Query failed: {e}")
            st.stop()

        # Extract answer and sources
        if isinstance(result, dict):
            answer = result.get("answer", result.get("output", "⚠️ No answer found."))
            sources = result.get("source_documents", [])
        elif isinstance(result, str):
            answer = result
            sources = []
        else:
            answer = str(result)
            sources = []

        # 🧠 Display answer
        st.subheader("🧠 Answer")
        st.write(answer)

        # 🔢 Confidence calculation
        try:
            embeddings = OpenAIEmbeddings()
            query_emb = embeddings.embed_query(query)
            doc_text = " ".join([getattr(s, "page_content", "") for s in sources])
            doc_emb = embeddings.embed_query(doc_text) if doc_text else query_emb
            conf = compute_confidence(query_emb, doc_emb)
        except Exception:
            conf = 0.0

        # 📊 Confidence Level Display
        st.subheader("📊 Confidence Level")
        if conf >= 80:
            color = "🟩"
        elif conf >= 50:
            color = "🟨"
        else:
            color = "🟥"
        st.markdown(f"**{color} {conf}% confidence in retrieved information**")

        # 📚 Source Documents Display
        st.subheader("📚 Sources")
        if sources:
            for i, s in enumerate(sources, 1):
                src_name = s.metadata.get("source", f"Document {i}")
                snippet = getattr(s, "page_content", "")[:300]
                with st.expander(f"📄 {i}. {src_name}"):
                    st.write(snippet + "...")
        else:
            st.info("No sources retrieved from FAISS vectorstore.")
else:
    st.info("⚙️ Click **'Build New FAISS Vectorstore'** or **'Load Existing FAISS Vectorstore'** first.")


