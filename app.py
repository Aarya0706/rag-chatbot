"""
app.py
Streamlit chat interface for querying the local RAG knowledge base.
Shows retrieved source chunks alongside each answer for transparency.

Author: Aarya Shirsath
"""

import os
import streamlit as st
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate

load_dotenv()

PERSIST_DIR = "chroma_store"
TOP_K = 5

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📚", layout="centered")

PROMPT_TEMPLATE = ChatPromptTemplate.from_template(
    """You are a helpful assistant that answers questions using ONLY the
context provided below. If the answer isn't in the context, say you don't
have enough information in the knowledge base — do not make anything up.

Context:
{context}

Question: {question}

Answer:"""
)


@st.cache_resource
def load_vectorstore():
    if not os.environ.get("GEMINI_API_KEY"):
        st.error("GEMINI_API_KEY is not set. Add it to your .env file or Streamlit secrets.")
        st.stop()

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GEMINI_API_KEY"],
    )
    if not os.path.exists(PERSIST_DIR):
        st.error(f"No vector store found at '{PERSIST_DIR}/'. Run `python ingest.py` first.")
        st.stop()

    return Chroma(
        collection_name="knowledge_base",
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )


@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.environ["GEMINI_API_KEY"],
        temperature=0.2,
    )


def answer_question(question, vectordb, llm):
    results = vectordb.similarity_search_with_score(question, k=TOP_K)
    if not results:
        return "I couldn't find anything relevant in the knowledge base.", []

    context = "\n\n---\n\n".join(doc.page_content for doc, _ in results)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = llm.invoke(prompt)

    sources = []
    for doc, score in results:
        source_name = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source_name}" + (f" (page {page + 1})" if page is not None else "")
        sources.append({"label": label, "snippet": doc.page_content[:200], "score": round(float(score), 3)})

    return response.content, sources


def main():
    st.title("📚 Document Q&A Assistant")
    st.caption("Ask questions about the documents you've ingested. Answers are grounded in retrieved context only.")

    vectordb = load_vectorstore()
    llm = load_llm()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['label']}** · distance {s['score']}")
                        st.caption(s["snippet"] + "...")

    if question := st.chat_input("Ask something about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base..."):
                answer, sources = answer_question(question, vectordb, llm)
            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"**{s['label']}** · distance {s['score']}")
                        st.caption(s["snippet"] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

    with st.sidebar:
        st.header("About")
        st.write(
            "This assistant retrieves relevant chunks from your document "
            "collection and asks Gemini to answer strictly from that context."
        )
        if st.button("Clear chat history"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
