import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="ConsultPrep AI", page_icon="◈", layout="wide")

st.title("◈ ConsultPrep AI")
st.caption("RAG-powered consulting case interview assistant")

with st.sidebar:
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2)

    mode = st.selectbox(
        "Mode",
        [
            "Answer Mode",
            "Interviewer Mode",
            "Framework Generator",
            "Hint Mode",
            "Cross-Document Analysis",
        ],
    )

    case_type = st.selectbox(
        "Case Type",
        [
            "Auto-detect",
            "Profitability",
            "Market Entry",
            "Pricing",
            "M&A",
            "Growth Strategy",
            "Operations",
        ],
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


uploaded_files = st.file_uploader(
    "Upload consulting case PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)


@st.cache_resource
def build_vectorstore(file_data):
    all_docs = []

    for file_name, file_bytes in file_data:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = file_name

        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(all_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(chunks, embeddings)


def retrieve_diverse_docs(vectorstore, query, max_docs=8):
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 12,
            "fetch_k": 35,
        },
    )

    retrieved_docs = retriever.invoke(query)

    source_counts = {}
    diverse_docs = []

    for doc in retrieved_docs:
        source = doc.metadata.get("source_file", "Unknown PDF")
        count = source_counts.get(source, 0)

        if count < 2:
            diverse_docs.append(doc)
            source_counts[source] = count + 1

        if len(diverse_docs) >= max_docs:
            break

    if len(diverse_docs) < 4:
        diverse_docs = retrieved_docs[:max_docs]

    return diverse_docs


def build_labelled_context(docs):
    context = ""

    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source_file", "Unknown PDF")
        page = doc.metadata.get("page", 0) + 1

        context += f"""
SOURCE {i}
Document: {source}
Page: {page}

{doc.page_content}

-----------------------------------
"""

    return context


def build_prompt(query, context, history, mode, case_type):
    mode_instructions = {
        "Answer Mode": """
Give a concise, structured answer.
Use bullets, not long paragraphs.
""",
        "Interviewer Mode": """
Act as a consulting interviewer.
Do not reveal the full solution immediately.
Ask 2-3 probing follow-up questions.
""",
        "Framework Generator": """
Generate a clean consulting framework or issue tree.
Use indentation and clear buckets.
""",
        "Hint Mode": """
Give only short Socratic hints.
Do not reveal the full answer.
""",
        "Cross-Document Analysis": """
Compare the retrieved documents explicitly.

Important:
- Identify common themes shared by the documents.
- Identify disagreements or unique perspectives.
- Explain why the approaches differ.
- Recommend the strongest practical framework, with 4-5 concrete buckets the candidate should use.
- Do NOT summarize documents independently.
""",
    }

    return f"""
You are a former McKinsey consultant helping a candidate prepare for consulting case interviews.

Case Type: {case_type}
Mode: {mode}

Mode Instruction:
{mode_instructions[mode]}

Use ONLY the retrieved context. If the uploaded PDFs do not contain enough information, say so clearly.

Conversation History:
{history}

Retrieved Context:
{context}

User Question:
{query}

Answer Format:
1. Executive Summary
- Maximum 3 bullets.

2. Cross-Document Synthesis
- State what the documents agree on.
- State how they differ.
- Explain why those differences matter.
- Avoid summarizing each document one-by-one.
3. Recommended Framework
- Show framework as a consulting issue tree
4. Recommendation
- End with one sharp consultant-style recommendation.


Rules:
- Keep the answer under 350 words unless the user asks for detail.
- Use bullets.
- Avoid repetition.
- Cite sources as [Source 1], [Source 2], etc.
- Mention source document names when useful.
"""


if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


st.markdown("### Quick Demo Questions")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("Profitability"):
        st.session_state.pending_query = (
            "Compare the profitability frameworks across the uploaded casebooks. "
            "Identify common elements, key differences, and recommend the best MECE framework "
            "for a declining-profits retail case."
        )

with col2:
    if st.button("Market Entry"):
        st.session_state.pending_query = (
            "Across the uploaded casebooks, compare the most common market-entry frameworks. "
            "What do they agree on, where do they differ, and what framework should I use in a McKinsey interview?"
        )

with col3:
    if st.button("M&A"):
        st.session_state.pending_query = (
            "Compare the M&A frameworks across the uploaded PDFs. "
            "What are the common due-diligence areas, and which framework is strongest?"
        )

with col4:
    if st.button("Interviewer"):
        st.session_state.pending_query = (
            "Run a profitability case interview with me. "
            "Ask me questions step by step instead of giving the full answer."
        )


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


chat_query = st.chat_input("Ask a consulting case question...")
query = chat_query or st.session_state.pending_query
st.session_state.pending_query = None


if uploaded_files:
    file_data = tuple((file.name, file.getvalue()) for file in uploaded_files)

    st.success(f"{len(uploaded_files)} PDF(s) uploaded and ready.")

    vectorstore = build_vectorstore(file_data)

    if query:
        st.session_state.messages.append(
            {"role": "user", "content": query}
        )

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Scanning casebooks across documents..."):
                docs = retrieve_diverse_docs(vectorstore, query, max_docs=8)
                context = build_labelled_context(docs)

                history = ""
                for msg in st.session_state.messages[-6:]:
                    history += f"{msg['role']}: {msg['content']}\n"

                prompt = build_prompt(
                    query=query,
                    context=context,
                    history=history,
                    mode=mode,
                    case_type=case_type,
                )

                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=temperature,
                )

                response = llm.invoke(prompt)
                answer = response.content

                sources_text = "\n\n### Sources Used\n"

                for i, doc in enumerate(docs, start=1):
                    source = doc.metadata.get("source_file", "Unknown PDF")
                    page = doc.metadata.get("page", 0) + 1
                    sources_text += f"- **Source {i}:** {source}, Page {page}\n"

                final_answer = answer + sources_text

                st.markdown(final_answer)

                with st.expander("View retrieved passages"):
                    for i, doc in enumerate(docs, start=1):
                        source = doc.metadata.get("source_file", "Unknown PDF")
                        page = doc.metadata.get("page", 0) + 1

                        st.markdown(f"#### Source {i}: {source}, Page {page}")
                        st.write(doc.page_content)

        st.session_state.messages.append(
            {"role": "assistant", "content": final_answer}
        )

else:
    st.info("Upload one or more consulting case PDFs to begin.")