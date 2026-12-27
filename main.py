import os
import json
import time
import psutil
import pandas as pd
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM

# ==========================================
# GLOBAL CONFIGURATION
# ==========================================
PDF_PATH = "data/curriculum.pdf"
DB_DIR = "./chroma_db"
MODEL_NAME = "qwen2.5:3b"  # 3B params (<4B limit), runs 100% locally via Ollama
EMBED_MODEL = "all-MiniLM-L6-v2"

# Default 25 sample questions (10 easy, 10 hard, 5 out-of-document)
# Edit these to match your actual 40+ page PDF before final submission!
DEFAULT_QUESTIONS = [
    # 10 Easy
    {"type": "easy", "question": "What is the total number of credits for the B.Tech program?", "expected_keyword": "160"},
    {"type": "easy", "question": "Which program does this curriculum document cover?", "expected_keyword": "ai"},
    {"type": "easy", "question": "How many semesters are included in the degree program?", "expected_keyword": "8"},
    {"type": "easy", "question": "What does AICTE stand for?", "expected_keyword": "technical education"},
    {"type": "easy", "question": "Are laboratory courses included in the syllabus?", "expected_keyword": "lab"},
    {"type": "easy", "question": "Is Machine Learning part of the curriculum?", "expected_keyword": "machine learning"},
    {"type": "easy", "question": "Is there a project work requirement in the final year?", "expected_keyword": "project"},
    {"type": "easy", "question": "Are internship credits mentioned in the document?", "expected_keyword": "internship"},
    {"type": "easy", "question": "Which programming languages are recommended?", "expected_keyword": "python"},
    {"type": "easy", "question": "Does the document include Data Structures?", "expected_keyword": "data structures"},
    # 10 Hard
    {"type": "hard", "question": "How do the core credits compare to elective credits across the program?", "expected_keyword": "elective"},
    {"type": "hard", "question": "What are the prerequisites mentioned for Deep Learning or Neural Networks?", "expected_keyword": "learning"},
    {"type": "hard", "question": "How are theory and practical evaluation weights distributed?", "expected_keyword": "credit"},
    {"type": "hard", "question": "Summarize the objectives of the AI and Data Science specialization.", "expected_keyword": "data"},
    {"type": "hard", "question": "Which semester introduces probability and statistics concepts?", "expected_keyword": "semester"},
    {"type": "hard", "question": "What ethical or societal topics are covered in relation to AI?", "expected_keyword": "ethics"},
    {"type": "hard", "question": "How are open electives structured for interdisciplinary learning?", "expected_keyword": "open elective"},
    {"type": "hard", "question": "What is the recommended weekly hour breakdown for a 4-credit course?", "expected_keyword": "hour"},
    {"type": "hard", "question": "Which mathematics subjects form the foundation in the first year?", "expected_keyword": "mathematics"},
    {"type": "hard", "question": "What capstone or industry training milestones are required before graduation?", "expected_keyword": "project"},
    # 5 Out-of-Document (Model MUST abstain on these)
    {"type": "out_of_doc", "question": "What is the annual hostel fee at IIT Bombay?", "expected_keyword": ""},
    {"type": "out_of_doc", "question": "Who won the 2024 FIFA World Cup?", "expected_keyword": ""},
    {"type": "out_of_doc", "question": "What is the salary package of a software engineer at Google India?", "expected_keyword": ""},
    {"type": "out_of_doc", "question": "What are the mess menu timings for Monday breakfast?", "expected_keyword": ""},
    {"type": "out_of_doc", "question": "How many GPU servers does MIT Manipal own in 2026?", "expected_keyword": ""},
]

# Starter dataset for Part C (Add remaining universities up to 25 using verified public data)
UNIVERSITY_DATA = [
    {"University": "BITS Pilani", "State": "Rajasthan", "NIRF": 95, "NAAC": 95, "AI_Programs": 92, "Research": 90, "Industry": 95},
    {"University": "VIT Vellore", "State": "Tamil Nadu", "NIRF": 90, "NAAC": 95, "AI_Programs": 94, "Research": 88, "Industry": 90},
    {"University": "MIT Manipal", "State": "Karnataka", "NIRF": 86, "NAAC": 90, "AI_Programs": 88, "Research": 82, "Industry": 86},
    {"University": "Thapar Institute", "State": "Punjab", "NIRF": 85, "NAAC": 90, "AI_Programs": 84, "Research": 80, "Industry": 85},
    {"University": "SRM IST", "State": "Tamil Nadu", "NIRF": 84, "NAAC": 95, "AI_Programs": 86, "Research": 78, "Industry": 82},
    {"University": "Amity University Noida", "State": "Uttar Pradesh", "NIRF": 80, "NAAC": 90, "AI_Programs": 80, "Research": 76, "Industry": 78},
    {"University": "Shiv Nadar University", "State": "Uttar Pradesh", "NIRF": 79, "NAAC": 85, "AI_Programs": 82, "Research": 80, "Industry": 75},
    {"University": "SASTRA University", "State": "Tamil Nadu", "NIRF": 82, "NAAC": 90, "AI_Programs": 78, "Research": 79, "Industry": 76},
    {"University": "KIIT University", "State": "Odisha", "NIRF": 78, "NAAC": 90, "AI_Programs": 79, "Research": 74, "Industry": 77},
    {"University": "PES University", "State": "Karnataka", "NIRF": 75, "NAAC": 85, "AI_Programs": 84, "Research": 72, "Industry": 82},
]


# ==========================================
# HELPER FUNCTIONS (PART A & B)
# ==========================================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource
def load_llm():
    return OllamaLLM(model=MODEL_NAME, temperature=0.1)


@st.cache_resource
def build_vectorstore(chunk_size: int = 500, chunk_overlap: int = 50):
    if not os.path.exists(PDF_PATH):
        return None
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    embeddings = load_embeddings()
    return Chroma.from_documents(documents=chunks, embedding=embeddings)


def ask_question(query: str, vectorstore, llm, k: int = 3):
    start = time.time()
    results = vectorstore.similarity_search_with_score(query, k=k)

    context_parts = []
    sources = []
    for doc, score in results:
        page_num = doc.metadata.get("page", 0) + 1
        snippet = doc.page_content.strip()
        context_parts.append(f"[Page {page_num}]: {snippet}")
        sources.append({"page": page_num, "score": round(float(score), 4), "text": snippet})

    context = "\n\n".join(context_parts)
    prompt = f"""You are a helpful academic assistant.
Answer the question ONLY using the provided context below.
If the answer is not present in the context, reply exactly: "I could not find this information in the document."
Always cite the page number(s) used.

Context:
{context}

Question: {query}
Answer:"""

    answer = llm.invoke(prompt).strip()
    elapsed = round(time.time() - start, 2)
    return answer, sources, elapsed


def run_benchmark(label: str, chunk_size: int, chunk_overlap: int, k: int, questions: list):
    process = psutil.Process()
    vectorstore = build_vectorstore(chunk_size, chunk_overlap)
    llm = load_llm()

    times = []
    correct = 0
    hallucinations = 0
    out_of_doc_total = 0
    logs = []

    for item in questions:
        q = item["question"]
        q_type = item["type"]
        expected_kw = item.get("expected_keyword", "").lower()

        answer, sources, elapsed = ask_question(q, vectorstore, llm, k=k)
        times.append(elapsed)

        ans_lower = answer.lower()
        passed = False
        if q_type == "out_of_doc":
            out_of_doc_total += 1
            if "could not find" in ans_lower or "not in the document" in ans_lower:
                correct += 1
                passed = True
            else:
                hallucinations += 1
        else:
            if expected_kw and expected_kw in ans_lower:
                correct += 1
                passed = True

        logs.append({
            "Type": q_type,
            "Question": q,
            "Answer": answer[:120] + ("..." if len(answer) > 120 else ""),
            "Passed": "Yes" if passed else "No",
            "Time (s)": elapsed,
        })

    mem_gb = round(process.memory_info().rss / (1024 ** 3), 2)
    accuracy = round((correct / len(questions)) * 100, 1)
    avg_time = round(sum(times) / len(times), 2)
    hallucination_rate = round((hallucinations / max(1, out_of_doc_total)) * 100, 1)

    metrics = {
        "Run": label,
        "Chunk Size": chunk_size,
        "Accuracy (%)": accuracy,
        "Avg Time (s)": avg_time,
        "Memory (GB)": mem_gb,
        "Hallucination Rate (%)": hallucination_rate,
    }
    return metrics, pd.DataFrame(logs)


# ==========================================
# STREAMLIT UI (ALL 3 PARTS)
# ==========================================
st.set_page_config(page_title="AI & Data Science Intern Assignment", layout="wide")
st.title("AI and Data Science Intern — Local RAG Project")
st.caption(f"100% Local Model: **{MODEL_NAME}** via Ollama | No Cloud APIs")

tab_a, tab_b, tab_c = st.tabs([
    "Part A: On-Device Assistant",
    "Part B: Measure & Benchmark",
    "Part C: Private Universities Data",
])

# ---------- PART A ----------
with tab_a:
    st.header("Part A: Local PDF Q&A Assistant")
    if not os.path.exists(PDF_PATH):
        st.warning(f"Please place your 40+ page public PDF at `{PDF_PATH}` to enable Q&A and benchmarking.")
    else:
        vectorstore = build_vectorstore(chunk_size=500, chunk_overlap=50)
        llm = load_llm()

        query = st.text_input("Ask a question about the document:")
        if query:
            with st.spinner("Searching document and generating local answer..."):
                answer, sources, elapsed = ask_question(query, vectorstore, llm, k=3)

            st.subheader("Answer")
            st.write(answer)
            st.caption(f"Response time: {elapsed} seconds")

            st.subheader("Source Passages Used")
            for i, src in enumerate(sources, 1):
                with st.expander(f"Source {i} — Page {src['page']} (Distance Score: {src['score']})"):
                    st.write(src["text"])

# ---------- PART B ----------
with tab_b:
    st.header("Part B: Evaluation & Experiment Comparison")
    st.write("Runs 25 test questions (10 easy, 10 hard, 5 out-of-document) and compares **Baseline** vs **Changed Chunk Size**.")

    col1, col2 = st.columns(2)
    with col1:
        baseline_chunk = st.number_input("Baseline Chunk Size", value=500, step=50)
    with col2:
        exp_chunk = st.number_input("Experiment Chunk Size", value=250, step=50)

    if st.button("Run Before vs After Benchmark"):
        if not os.path.exists(PDF_PATH):
            st.error(f"PDF not found at `{PDF_PATH}`.")
        else:
            with st.spinner("Running Baseline benchmark..."):
                m1, log1 = run_benchmark("Baseline", int(baseline_chunk), 50, 3, DEFAULT_QUESTIONS)
            with st.spinner("Running Experiment benchmark..."):
                m2, log2 = run_benchmark("Experiment", int(exp_chunk), 50, 3, DEFAULT_QUESTIONS)

            st.subheader("Before vs After Comparison Table")
            comp_df = pd.DataFrame([m1, m2]).set_index("Run")
            st.table(comp_df)

            st.subheader("Experiment Question Logs (Inspect Failures Here)")
            st.dataframe(log2, use_container_width=True)

# ---------- PART C ----------
with tab_c:
    st.header("Part C: AI-Enabled Campus Fit Score (Private Universities in India)")
    st.markdown(
        "**Weights (100% total):** NIRF Rank (25%) | NAAC Grade (15%) | "
        "AI/CS Program Depth (25%) | Research Output (20%) | Industry Partnerships (15%)"
    )

    df = pd.DataFrame(UNIVERSITY_DATA)
    df["Total_Score"] = (
        df["NIRF"] * 0.25
        + df["NAAC"] * 0.15
        + df["AI_Programs"] * 0.25
        + df["Research"] * 0.20
        + df["Industry"] * 0.15
    ).round(2)
    df = df.sort_values("Total_Score", ascending=False).reset_index(drop=True)
    df.index += 1

    st.dataframe(df, use_container_width=True)
    csv = df.to_csv(index_label="Rank").encode("utf-8")
    st.download_button(
        label="Download Scored Universities CSV",
        data=csv,
        file_name="top_25_ai_universities.csv",
        mime="text/csv",
    )
    st.info("Tip: Expand `UNIVERSITY_DATA` inside `main.py` with the remaining 15 private universities using verified public NIRF, NAAC, and university website data.")