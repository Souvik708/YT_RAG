import os, re
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()
st.set_page_config(page_title="YouTube RAG (Gemini + FAISS)", page_icon="🎬", layout="wide")

def parse_video_id(inp: str) -> str:
    """Accepts a YouTube URL or raw ID and returns the 11-char ID."""
    m = re.search(r'(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})', inp)
    return m.group(1) if m else inp.strip()

@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str, language: str) -> str:
    """Fetch and flatten transcript text in the requested language."""
    ytt_api = YouTubeTranscriptApi()
    fetched = ytt_api.fetch(video_id, languages=[language])  # iterable of items with .text
    return " ".join(item.text for item in fetched)

def build_retriever(transcript: str, chunk_size: int, chunk_overlap: int, k: int):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = splitter.create_documents([transcript])
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectordb = FAISS.from_documents(docs, embeddings)
    retriever = vectordb.as_retriever(
        search_type="mmr", 
        search_kwargs={"k": 3, "lambda_mult": 1}  # k = top results, lambda_mult = relevance-diversity balance
    )
    return retriever, docs

def make_chain(retriever, temperature: float):
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=temperature)
    prompt = PromptTemplate(
        template=(
            "You are a helpful assistant.\n"
            "Answer ONLY using the provided transcript context.\n"
            "If the context is insufficient, say you don't know.\n\n"
            "{context}\n\nQuestion: {question}"
        ),
        input_variables=["context", "question"],
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    parallel = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })
    parser = StrOutputParser()
    return parallel | prompt | model | parser

def main():
    # st.markdown(
    #     """
    #     <style>
    #     .stApp {
    #         background: linear-gradient(to bottom right, #1e3c72, #2a5298);
    #         color: white;
    #     }
    #     </style>
    #     """,
    #     unsafe_allow_html=True
    # )

    st.title("🎬 YouTube RAG with Gemini + FAISS")
    st.write("Paste a YouTube link or ID, build the index, and ask transcript-grounded questions.")

    with st.sidebar:
        st.subheader("Settings")
        st.caption(f"GOOGLE_API_KEY found: {'FOUND' if os.getenv('GOOGLE_API_KEY') else 'ERROR-api not found'} (set in .env)")
        lang = st.selectbox("Transcript language", ["en", "hi", "bn", "te", "ta", "mr"], index=0)
        chunk_size = st.slider("Chunk size", 256, 2000, 1000, step=64)
        chunk_overlap = st.slider("Chunk overlap", 0, 400, 200, step=16)
        k = st.slider("Top-K passages", 1, 10, 4)
        temperature = st.slider("LLM temperature", 0.0, 1.0, 0.2, step=0.1)

    col1, col2 = st.columns([2, 1])
    with col1:
        url_or_id = st.text_input("YouTube URL or ID", placeholder="https://www.youtube.com/watch?v=XXXXXXXXXXX")
    with col2:
        build = st.button("Build index / Refresh", type="primary")

    if build and url_or_id:
        vid = parse_video_id(url_or_id)
        try:
            with st.spinner("Fetching transcript…"):
                transcript = fetch_transcript(vid, lang)
            with st.spinner("Building retriever…"):
                retriever, docs = build_retriever(transcript, chunk_size, chunk_overlap, k)
            st.session_state["retriever"] = retriever
            st.session_state["docs"] = docs
            st.success("Index ready! Ask a question below.")
        except TranscriptsDisabled:
            st.error("Transcripts are disabled for this video.")
        except NoTranscriptFound:
            st.error(f"No transcript available in language “{lang}”. Try another language.")
        except Exception as e:
            st.exception(e)

    question = st.text_input("Your question", placeholder="e.g., Summarize the video")
    ask = st.button("Ask")

    if ask:
        retriever = st.session_state.get("retriever")
        if not retriever:
            st.warning("Please build the index first.")
            st.stop()

        with st.spinner("Thinking…"):
            chain = make_chain(retriever, temperature)
            try:
                answer = chain.invoke(question)
            except Exception as e:
                st.exception(e)
                return

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Show supporting chunks"):
            docs = retriever.get_relevant_documents(question)
            for i, d in enumerate(docs, 1):
                st.markdown(f"**Chunk {i}**")
                st.write(d.page_content[:1200] + ("…" if len(d.page_content) > 1200 else ""))

    with st.expander("How it works"):
        st.markdown("""
- Fetch the YouTube transcript (`youtube-transcript-api`)
- Split into overlapping chunks (LangChain)
- Embed with Gemini (`models/embedding-001`) and index in FAISS
- Retrieve top-*k* chunks and generate grounded answers with Gemini
        """)

if __name__ == "__main__":
    main()
