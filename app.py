## ============================================================
## LangChain: Summarize Text From YouTube or Website
## Fixed for LangChain v1 — all deprecated APIs updated
## ============================================================

import validators
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate          # Fix 1: langchain.prompts → langchain_core.prompts
from langchain_core.output_parsers import StrOutputParser  # Fix 2: replaces load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader

# ── Streamlit config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LangChain: Summarize Text From YT or Website",
    page_icon="🦜"
)
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader("Summarize URL")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")

generic_url = st.text_input(
    "URL",
    label_visibility="collapsed",
    placeholder="Paste a YouTube or website URL here"
)

# ── Prompt ────────────────────────────────────────────────────────────────────
prompt = PromptTemplate(
    template="""
    Provide a summary of the following content in 300 words:
    Content: {text}
    """,
    input_variables=["text"]
)

# ── Summarize button ──────────────────────────────────────────────────────────
if st.button("Summarize the Content from YT or Website"):

    # ── Validation ────────────────────────────────────────────────────────────
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide the information to get started.")
        st.stop()

    if not validators.url(generic_url):
        st.error("Please enter a valid URL — a YouTube video URL or a website URL.")
        st.stop()

    try:
        with st.spinner("Loading and summarizing..."):

            # Fix 3: Gemma-7b-It decommissioned → llama-3.1-8b-instant
            # Fix 4: LLM moved inside button block — avoids crash when no API key on load
            llm = ChatGroq(
                model="llama-3.1-8b-instant",
                groq_api_key=groq_api_key
            )

            # ── Load content ──────────────────────────────────────────────────
            if "youtube.com" in generic_url or "youtu.be" in generic_url:
                # Fix 5: add_video_info=True causes HTTP 400 (pytube blocked by YouTube)
                #         → set add_video_info=False
                loader = YoutubeLoader.from_youtube_url(
                    generic_url,
                    add_video_info=False
                )
            else:
                loader = UnstructuredURLLoader(
                    urls=[generic_url],
                    ssl_verify=False,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/116.0.0.0 Safari/537.36"
                        )
                    }
                )

            docs = loader.load()

            if not docs:
                st.error(
                    "Could not load content from the URL. "
                    "The video may have no transcript or captions disabled."
                )
                st.stop()

            # Fix 6: load_summarize_chain + chain.run() removed in v1
            #         → replaced with LCEL: prompt | llm | StrOutputParser()
            chain = prompt | llm | StrOutputParser()

            full_text      = "\n\n".join(doc.page_content for doc in docs)
            output_summary = chain.invoke({"text": full_text})

            st.success(output_summary)

    except Exception as e:
        st.exception(f"Exception: {e}")