import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag_pipeline import generate_answer
from summarizer import summarize_report
from vector_store import VectorStore


load_dotenv()

st.set_page_config(page_title="Medical RAG Chatbot", layout="wide")
st.title("Medical Report Summarization + RAG Chatbot")


def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def prepare_vector_store(report_text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(report_text)

    vector_db = VectorStore()
    vector_db.build_index(chunks)
    return vector_db


uploaded_file = st.file_uploader("Upload Medical Report", type="pdf")

if uploaded_file is not None:
    try:
        report_text = extract_pdf_text(uploaded_file)
    except Exception as exc:
        st.error(f"Failed to read the PDF: {exc}")
        st.stop()

    if not report_text:
        st.error("No readable text was found in the uploaded PDF.")
        st.stop()

    current_file_name = uploaded_file.name
    cached_file_name = st.session_state.get("current_file_name")

    if cached_file_name != current_file_name:
        try:
            st.session_state["report_text"] = report_text
            st.session_state["vector_db"] = prepare_vector_store(report_text)
            st.session_state["current_file_name"] = current_file_name
        except Exception as exc:
            st.error(f"Failed to prepare the report for question answering: {exc}")
            st.stop()

    st.subheader("Medical Report Loaded")

    if st.button("Generate Summary"):
        try:
            summary = summarize_report(st.session_state["report_text"])
            st.subheader("Report Summary")
            st.write(summary)
        except Exception as exc:
            st.error(f"Failed to generate summary: {exc}")

    st.subheader("Ask Questions About Report")
    question = st.text_input("Enter your question")

    if question:
        retrieved_chunks = st.session_state["vector_db"].search(question, k=5)

        if not retrieved_chunks:
            st.warning("No relevant report sections were retrieved for this question.")
        else:
            try:
                answer = generate_answer(
                    retrieved_chunks,
                    question,
                    report_text=st.session_state["report_text"],
                )
                st.write("Answer:")
                st.write(answer)
            except Exception as exc:
                st.error(f"Failed to generate answer: {exc}")
else:
    st.info("Upload a PDF medical report to generate a summary and ask questions about it.")