import io

import streamlit as st
from docx import Document as DocxFile
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # small model, runs on your laptop

st.set_page_config(page_title="IntelliAssist AI", page_icon="📘", layout="wide")

st.markdown("""
<style>
.stApp, header[data-testid="stHeader"] {background:#071f22;}
section[data-testid="stSidebar"] {background:#0d2e32;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {color:#f2fbfa;}
.stApp button p, [data-testid="stFileUploader"] section * {color:#0d2e32;}
.stApp button {background:#e6fffb;}
.hero {text-align:center; padding:25px;}
.hero h1 {color:#5eead4 !important; font-size:48px;}
.card {background:#103a3f; border:1px solid #2dd4bf; border-radius:16px; padding:22px; min-height:170px;}
.card h3 {color:#5eead4 !important;}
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
choice = st.radio("Menu", ["Home", "Ask Documents", "Summarise"],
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
        docs = st.session_state.index.similarity_search(question, k=3)
        context = "\n\n".join(d.page_content for d in docs)
        with st.spinner("Thinking... this can take a minute"):
            answer = ask_llm(
                "Answer briefly using only the context. If the answer is not there, "
                "say: Not found in your documents.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}")
        st.chat_message("assistant").write(answer)
        with st.expander("Sources"):
            for d in docs:
                st.markdown(f"**{d.metadata['source']}, {d.metadata['page']}**")
                st.text(d.page_content)
        history += [{"role": "user", "text": question},
                    {"role": "assistant", "text": answer}]