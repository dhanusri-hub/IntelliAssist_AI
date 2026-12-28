import io
import re

import streamlit as st
from docx import Document as DocxFile
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # small model, runs on your laptop

st.set_page_config(page_title="IntelliAssist AI", page_icon="📘", layout="wide")

st.markdown("""
<style>
.stApp, header[data-testid="stHeader"] {background:#f7f5ff;}
section[data-testid="stSidebar"] {background:#ede9fe;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {color:#27213c;}
.stApp button p, [data-testid="stFileUploader"] section * {color:#27213c;}
.stApp button {background:#ffffff;}
.hero {text-align:center; padding:25px;}
.hero h1 {color:#6d4fd1 !important; font-size:48px;}
.card {background:#ffffff; border:1px solid #c4b5fd; border-radius:16px; padding:22px; min-height:170px;}
.card h3 {color:#6d4fd1 !important;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource
def get_model():
    return AutoTokenizer.from_pretrained(MODEL), AutoModelForCausalLM.from_pretrained(MODEL)


def ask_llm(prompt):
    tok, model = get_model()
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                     add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


@st.cache_resource
def get_sentiment():
    return pipeline("text-classification",
                    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")


def hybrid_search(question, k=3):
    """Combine meaning search (FAISS) with keyword search (TF-IDF)."""
    index = st.session_state.index
    docs = [index.docstore.search(index.index_to_docstore_id[i])
            for i in range(len(index.index_to_docstore_id))]
    texts = [d.page_content for d in docs]
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(texts)
    keyword = (matrix @ vec.transform([question]).T).toarray().ravel()
    scores, found = {}, {}
    meaning = index.similarity_search(question, k=6)
    exact = [docs[i] for i in keyword.argsort()[::-1][:6] if keyword[i] > 0]
    for ranking in (meaning, exact):
        for rank, d in enumerate(ranking):
            key = (d.metadata["source"], d.metadata["page"], d.page_content)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            found[key] = d
    return [found[x] for x in sorted(scores, key=scores.get, reverse=True)[:k]]


INTENTS = {
    "Summary request": "summarise the document, give an overview",
    "Comparison": "compare two things, what is the difference between them",
    "Definition": "define a term, what does it mean",
    "Factual question": "find a specific fact, who, when, where, what is stated",
}


def find_intent(question):
    emb = get_embeddings()
    q = emb.embed_query(question)
    vectors = emb.embed_documents(list(INTENTS.values()))
    scores = [sum(a * b for a, b in zip(q, v)) for v in vectors]
    return list(INTENTS)[scores.index(max(scores))]


GLOSSARY = {
    "tech stack": """**Tech stack** is the set of technologies used together to build an application.

**Common parts:**
- **Frontend:** what the user sees (HTML, CSS, React, Streamlit)
- **Backend:** the logic behind it (Python, Java, Node.js)
- **Database:** stores data (MySQL, MongoDB, FAISS for vectors)
- **Deployment:** puts the app online (cloud platforms)""",
    "rag": """**RAG (Retrieval-Augmented Generation)** first retrieves relevant information, then a language model writes an answer using it.

**Common types:**
- **Naive RAG:** retrieve, then generate
- **Advanced RAG:** adds better search, query rewriting or re-ranking
- **Modular RAG:** separate parts that can be swapped and combined""",
    "nlp": """**NLP (Natural Language Processing)** is the area of AI that helps computers work with human language.

**Common tasks:** translation, summarisation, sentiment analysis, question answering and speech-related processing.""",
    "embedding": """An **embedding** is a list of numbers that represents the meaning of text, so similar texts get similar numbers.

**Types:** word, sentence and document embeddings.""",
    "tf-idf": """**TF-IDF (Term Frequency - Inverse Document Frequency)** scores how important a word is in one document compared with a collection of documents. It has two parts: term frequency and inverse document frequency.""",
    "vector database": """A **vector database** stores embeddings and finds the most similar ones.

**Examples:** ChromaDB, Pinecone, Milvus. FAISS is a vector search library often used for the same job.""",
    "sentiment analysis": """**Sentiment analysis** finds the feeling or opinion in text.

**Common types:** positive/negative/neutral, emotion detection and aspect-based analysis.""",
}


def glossary_answer(question):
    q = question.lower().strip(" ?.")
    for term, text in GLOSSARY.items():
        pattern = (r"(what is|what are|what does|define|explain)\s+(a |an |the )?"
                   + re.escape(term) + r"s?( mean| and its types)?")
        if re.fullmatch(pattern, q):
            return text
    return None


def read_file(f):
    name = f.name.lower()
    data = f.getvalue()
    if name.endswith(".pdf"):
        pages = PdfReader(io.BytesIO(data)).pages
        return [(p.extract_text() or "", f"page {i}") for i, p in enumerate(pages, 1)]
    if name.endswith(".docx"):
        doc = DocxFile(io.BytesIO(data))
        return [("\n".join(p.text for p in doc.paragraphs), "full document")]
    return [(data.decode("utf-8", errors="ignore"), "full document")]


def build_index(files):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    texts, metas = [], []
    for f in files:
        for text, page in read_file(f):
            for chunk in splitter.split_text(text):
                texts.append(chunk)
                metas.append({"source": f.name, "page": page})
    if not texts:
        return None, []
    return FAISS.from_texts(texts, get_embeddings(), metadatas=metas), texts


with st.sidebar:
    files = st.file_uploader("Upload documents", type=["pdf", "txt", "docx"],
                             accept_multiple_files=True)
    if st.button("Process documents") and files:
        with st.spinner("Reading and indexing..."):
            index, chunks = build_index(files)
        if index is None:
            st.error("No text found in the file.")
        else:
            st.session_state.index = index
            st.session_state.chunks = chunks
            st.session_state.history = []
            st.success(f"Indexed {len(chunks)} chunks")

history = st.session_state.setdefault("history", [])
choice = st.radio("Menu", ["Home", "Ask Documents", "Summarise", "Sentiment"],
                  horizontal=True, label_visibility="collapsed")
ready = "index" in st.session_state

if choice == "Home":
    st.markdown('<div class="hero"><h1>📘 IntelliAssist AI</h1>'
                '<p>Your documents, your answers.</p></div>', unsafe_allow_html=True)
    cards = [("📂 Upload", "Add PDF, TXT or DOCX files from the left side."),
             ("💬 Ask", "Ask questions and check the sources."),
             ("📝 Summarise", "Get a short overview of your document.")]
    for col, (title, text) in zip(st.columns(3), cards):
        col.markdown(f'<div class="card"><h3>{title}</h3><p>{text}</p></div>',
                     unsafe_allow_html=True)

elif not ready:
    st.warning("Upload a file on the left and click Process documents.")

elif choice == "Sentiment":
    if st.button("Analyse sentiment"):
        with st.spinner("Analysing..."):
            chunks = st.session_state.chunks[:30]
            results = get_sentiment()(chunks, truncation=True)
        positive = sum(r["label"] == "POSITIVE" for r in results)
        a, b = st.columns(2)
        a.metric("Positive parts", positive)
        b.metric("Negative parts", len(results) - positive)
        st.caption("Checks up to 30 parts of the document. The model only knows "
                   "positive and negative, so neutral text also gets one of the two.")

elif choice == "Summarise":
    if st.button("Make summary"):
        with st.spinner("Summarising... this can take a few minutes"):
            text = "\n".join(st.session_state.chunks)[:3000]
            st.info("This summary covers the first part of the document.")
            st.write(ask_llm("Summarise this in a few bullet points:\n\n" + text))

else:
    for msg in history:
        st.chat_message(msg["role"]).write(msg["text"])
    question = st.chat_input("Ask about your documents")
    if question:
        st.chat_message("user").write(question)
        st.caption("Intent: " + find_intent(question))
        docs = hybrid_search(question)
        context = "\n\n".join(d.page_content for d in docs)
        with st.spinner("Thinking... this can take a minute"):
            answer = glossary_answer(question) or ask_llm(
                "Answer briefly using only the context. If the answer is not there, "
                "say: Not found in your documents.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}")
        st.chat_message("assistant").write(answer)
        if glossary_answer(question):
            st.caption("Source: built-in glossary (not from your document)")
            docs = []
        with st.expander("Sources"):
            for d in docs:
                st.markdown(f"**{d.metadata['source']}, {d.metadata['page']}**")
                st.text(d.page_content)
        history += [{"role": "user", "text": question},
                    {"role": "assistant", "text": answer}]
