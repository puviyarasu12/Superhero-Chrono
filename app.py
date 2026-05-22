import streamlit as st
import os
import requests
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

CHROMA_DIR = "./chroma_db"


def parse_character_profile(page_content):
    profile = {
        "Character Name": "Unknown",
        "Full Name": "Unknown",
        "Aliases": "",
        "Publisher": "",
        "Alignment": "",
        "Power Stats": {},
        "Appearance": "",
        "Occupation": "",
        "Base of Operations": "",
        "Group Affiliation": "",
    }

    for raw_line in str(page_content).splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()

        if key == "Power Stats":
            stats = {}
            for part in value.split(","):
                if ":" in part:
                    stat_key, stat_value = part.split(":", 1)
                    stats[stat_key.strip().title()] = stat_value.strip()
            profile[key] = stats
        elif key in profile:
            profile[key] = value

    return profile


def clean_response_text(response_text):
    text = str(response_text).strip()
    text = text.replace("```text", "")
    text = text.replace("```", "")
    return text.strip()


def build_theme_css(theme_mode):
    if theme_mode == "Dark":
        root_vars = "--card-bg:#0f172a;--surface:#111827;--muted:#94a3b8;--accent:#38bdf8;--border:#223044;--text:#e5eefb"
        app_bg = "background: radial-gradient(circle at top left, #07111f 0%, #0b1220 48%, #111827 100%);"
        answer_bg = "background:#0b1220;"
        answer_border = "border:1px solid rgba(148,163,184,0.18);"
        chip_bg = "background: rgba(56, 189, 248, 0.12); color: #dbeafe; border: 1px solid rgba(56, 189, 248, 0.25);"
        detail_bg = "background: rgba(15, 23, 42, 0.72);"
        header_bg = "background: rgba(15, 23, 42, 0.82);"
    else:
        root_vars = "--card-bg:#ffffff;--surface:#f8fafc;--muted:#64748b;--accent:#0f766e;--border:#e2e8f0;--text:#0f172a"
        app_bg = "background: radial-gradient(circle at top left, #eefdfd 0%, #f8fafc 45%, #f1f5f9 100%);"
        answer_bg = "background:#ffffff;"
        answer_border = "border:1px solid var(--border);"
        chip_bg = "background:#ecfeff; color:#155e75; border:1px solid #cffafe;"
        detail_bg = "background:var(--surface);"
        header_bg = "background: rgba(255,255,255,0.82);"

    return f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
    :root{{{root_vars}}}
    .stApp {{{app_bg} color: var(--text);}}
    body {{font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial;}}
    .main .block-container {{padding-top: 2rem; max-width: 1200px;}}
    .app-header {{padding: 22px 24px; border: 1px solid var(--border); border-radius: 20px; background: {header_bg}; box-shadow: 0 18px 50px rgba(15, 23, 42, 0.07); backdrop-filter: blur(10px);}}
    .app-header h1{{margin:0; font-size:34px; letter-spacing: -0.03em}}
    .app-header .subtitle{{color:var(--muted); margin-top:6px; font-size:15px}}
    .character-card{{display:flex;gap:22px;padding:22px;border-radius:20px;background:linear-gradient(180deg, var(--card-bg) 0%, var(--surface) 100%);box-shadow:0 16px 40px rgba(15,23,42,0.10);margin:18px 0;border:1px solid var(--border)}}
    .character-card .left img{{width:260px;height:260px;border-radius:18px;object-fit:cover;box-shadow:0 10px 24px rgba(15,23,42,0.10)}}
    .character-card .left .no-image{{width:260px;height:260px;display:flex;align-items:center;justify-content:center;background:linear-gradient(135deg, var(--surface) 0%, var(--border) 100%);border-radius:18px;color:var(--muted);font-weight:600}}
    .character-card .right{{flex:1}}
    .character-card .right .eyebrow{{text-transform:uppercase;letter-spacing:0.16em;font-size:11px;color:var(--accent);font-weight:700;margin-bottom:8px}}
    .character-card .right h3{{margin:0;font-size:28px;line-height:1.1}}
    .badge-row{{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 16px}}
    .badge{{display:inline-flex;align-items:center;padding:6px 10px;border-radius:999px;{chip_bg};font-size:12px;font-weight:700}}
    .detail-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
    .detail-row{{padding:14px 16px;border:1px solid var(--border);border-radius:14px;{detail_bg}}}
    .detail-row span{{display:block;font-size:11px;letter-spacing:0.08em;text-transform:uppercase;color:var(--muted);margin-bottom:6px}}
    .detail-row strong{{font-size:14px;color:var(--text);font-weight:600;line-height:1.45}}
    .section-title{{font-size:14px;font-weight:800;letter-spacing:0.08em;text-transform:uppercase;color:var(--accent);margin:24px 0 10px}}
    .answer-card{{padding:20px 22px;border-radius:18px;{answer_bg} {answer_border} box-shadow:0 12px 26px rgba(15,23,42,0.05);line-height:1.7;color:var(--text)}}
    .sidebar .stHeader{{font-weight:600}}
    .stButton>button{{border-radius:10px}}
    .stMetric{{background:var(--card-bg);border:1px solid var(--border);border-radius:14px;padding:12px 10px;box-shadow:0 8px 18px rgba(15,23,42,0.05)}}
    @media (max-width:720px){{.character-card{{flex-direction:column}}.character-card .left img,.character-card .left .no-image{{width:100%;height:auto;min-height:240px}}.detail-grid{{grid-template-columns:1fr}}}}
    </style>
    """


def render_character_result(top_doc, image_url, character_name, response_text):
    profile = parse_character_profile(top_doc.page_content)
    response_body = clean_response_text(response_text)
    power_stats = profile.get("Power Stats", {})

    top_badges = [
        profile.get("Publisher", ""),
        profile.get("Alignment", ""),
        profile.get("Group Affiliation", ""),
    ]
    top_badges = [badge for badge in top_badges if badge]

    image_block = (
        f'<img src="{image_url}" alt="{character_name}"/>'
        if image_url
        else '<div class="no-image">No image available</div>'
    )

    badge_html = "".join(
        f'<span class="badge">{badge}</span>' for badge in top_badges
    )

    profile_rows = [
        ("Full Name", profile.get("Full Name", "Unknown")),
        ("Aliases", profile.get("Aliases", "None listed")),
        ("Occupation", profile.get("Occupation", "")),
        ("Base", profile.get("Base of Operations", "")),
        ("Appearance", profile.get("Appearance", "")),
    ]

    profile_rows_html = "".join(
        f"<div class='detail-row'><span>{label}</span><strong>{value or '—'}</strong></div>"
        for label, value in profile_rows
    )

    card_html = f"""
    <div class="character-card">
      <div class="left">{image_block}</div>
      <div class="right">
        <div class="eyebrow">Local ChromaDB Result</div>
        <h3>{character_name}</h3>
        <div class="badge-row">{badge_html}</div>
        <div class="detail-grid">{profile_rows_html}</div>
      </div>
    </div>
    """

    st.markdown(card_html, unsafe_allow_html=True)

    if power_stats:
        st.markdown('<div class="section-title">Power Profile</div>', unsafe_allow_html=True)
        stat_labels = list(power_stats.keys())
        stat_values = list(power_stats.values())
        stat_cols = st.columns(len(stat_labels))
        for column, label, value in zip(stat_cols, stat_labels, stat_values):
            with column:
                st.metric(label, value)

    st.markdown('<div class="section-title">Answer</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="answer-card">{response_body.replace("\n", "<br>")}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("View raw character record"):
        st.code(top_doc.page_content, language="text")


def is_quota_or_rate_limit_error(error):
    error_text = str(error).lower()
    return any(
        phrase in error_text
        for phrase in [
            "resource_exhausted",
            "quota exceeded",
            "rate limit",
            "too many requests",
            "429",
        ]
    )


def is_invalid_api_key_error(error):
    error_text = str(error).lower()
    return any(
        phrase in error_text
        for phrase in [
            "api_key_invalid",
            "api key not found",
            "please pass a valid api key",
            "invalid_argument",
        ]
    )


def resolve_gemini_api_key(sidebar_api_key):
    if sidebar_api_key:
        return sidebar_api_key

    env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env_key:
        return env_key

    try:
        secrets_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        if secrets_key:
            return secrets_key
    except Exception:
        pass

    return None

st.set_page_config(page_title="Superhero RAG", page_icon="🦸‍♂️", layout="wide")

with st.sidebar:
    theme_mode = st.selectbox("Theme", ["Light", "Dark"], index=1)

st.markdown(build_theme_css(theme_mode), unsafe_allow_html=True)

st.markdown(
        """
        <div class="app-header">
            <h1>🦸‍♂️ Superhero Character RAG</h1>
            <div class="subtitle">Ask detailed, sourced questions about superheroes — clear, structured answers.</div>
        </div>
        """,
        unsafe_allow_html=True,
)

# Function to fetch available Gemini models
@st.cache_data(ttl=3600)
def get_gemini_models(api_key):
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            models = []
            for m in data.get('models', []):
                if 'generateContent' in m.get('supportedGenerationMethods', []):
                    # Extract just the name part after 'models/'
                    name = m.get('name', '').replace('models/', '')
                    if name:
                        models.append(name)
            return models
    except Exception:
        pass
    return ["gemini-1.5-flash", "gemini-pro", "gemini-2.0-flash", "gemini-2.5-flash"]

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    llm_provider = st.selectbox("LLM Provider", ["No LLM (Direct Display)", "Google Gemini", "Local (Ollama)"])
    
    api_key = None
    ollama_model = None
    gemini_model = None
    
    if llm_provider == "Google Gemini":
        api_key = st.text_input("Gemini API Key", type="password", help="Enter your Gemini API key to generate responses.")
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            available_models = get_gemini_models(api_key)
            if available_models:
                gemini_model = st.selectbox("Select Gemini Model", available_models)
            else:
                gemini_model = st.text_input("Enter Gemini Model Name", value="gemini-1.5-flash")
    elif llm_provider == "Local (Ollama)":
        st.info("Make sure you have [Ollama](https://ollama.com/) installed and running on your machine.")
        ollama_model = st.text_input("Ollama Model Name", value="tinyllama", help="Enter the name of the model you have pulled in Ollama (e.g., llama3, tinyllama).")
    else:
        st.info("This option bypasses the generative AI step entirely to save resources. It simply displays the raw character data found by the embedding search.")
        
    st.markdown("---")
    st.markdown("This system uses:")
    st.markdown("- **Streamlit** for UI")
    st.markdown("- **ChromaDB** for local vector storage")
    st.markdown("- **Sentence Transformers** (`all-MiniLM-L6-v2`) for embeddings")
    st.markdown(f"- **{llm_provider}** for response generation")

@st.cache_resource
def load_vectorstore():
    if not os.path.exists(CHROMA_DIR):
        st.error("Vector database not found. Please run `python ingest_data.py` first.")
        return None
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    return vectorstore

vectorstore = load_vectorstore()

if vectorstore:
    query = st.chat_input("E.g., Who is the web-slinging hero from Queens?")
    
    if query:
        st.chat_message("user").write(query)
        gemini_api_key = resolve_gemini_api_key(api_key)
        
        # Validation
        if llm_provider == "Google Gemini" and not gemini_api_key:
            st.error("No Gemini API key found. Add it in the sidebar or set GEMINI_API_KEY / GOOGLE_API_KEY.")
        elif llm_provider == "Local (Ollama)" and not ollama_model:
            st.error("Please enter an Ollama Model Name.")
        else:
            with st.spinner("Searching and generating response..."):
                # Retrieve the top most relevant document
                retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
                docs = retriever.invoke(query)
                
                if not docs:
                    st.warning("No relevant character found.")
                else:
                    # Get the top document for image and primary context
                    top_doc = docs[0]
                    context = "\n\n".join([doc.page_content for doc in docs])
                    image_url = top_doc.metadata.get("image_url", "")
                    character_name = top_doc.metadata.get("name", "Unknown")
                    
                    if llm_provider == "No LLM (Direct Display)":
                        response = f"**I found a match! Here are the raw details:**\n\n```text\n{top_doc.page_content}\n```"
                        render_character_result(top_doc, image_url, character_name, response)
                    else:
                        # LLM Generation Setup
                        if llm_provider == "Google Gemini":
                            llm = ChatGoogleGenerativeAI(
                                model=gemini_model,
                                temperature=0.7,
                                google_api_key=gemini_api_key,
                            )
                        else:
                            llm = ChatOllama(model=ollama_model, temperature=0.7)
                        
                        prompt = ChatPromptTemplate.from_template(
                            "You are a comic book expert. Answer the user's question based strictly on the following character context.\n\n"
                            "Context:\n{context}\n\n"
                            "Question: {question}\n\n"
                            "Write a highly detailed, comprehensive response. Be sure to include EVERYTHING available in the context: their full name, every single power stat (Intelligence, Strength, etc.), physical appearance, background, occupation, affiliations, and aliases. Use bullet points or bold text to make it easy to read, but make sure the answer is thorough and exciting! If the context doesn't contain the answer, say you don't know based on the provided data."
                        )
                        
                        chain = (
                            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
                            | prompt
                            | llm
                            | StrOutputParser()
                        )
                        
                        try:
                            response = chain.invoke({"context": context, "question": query})
                            
                            # Display response
                            render_character_result(top_doc, image_url, character_name, response)
                        except Exception as e:
                            if llm_provider == "Google Gemini" and is_quota_or_rate_limit_error(e):
                                st.warning(
                                    "Gemini quota or rate limit reached. Showing the matched character data without LLM generation."
                                )
                                fallback_response = (
                                    "**I found a match, but the Gemini quota was exceeded. Here are the raw details:**\n\n"
                                    f"```text\n{top_doc.page_content}\n```"
                                )
                                render_character_result(top_doc, image_url, character_name, fallback_response)
                            elif llm_provider == "Google Gemini" and is_invalid_api_key_error(e):
                                st.error(
                                    "Gemini rejected the API key. Please enter a valid key in the sidebar or set GEMINI_API_KEY / GOOGLE_API_KEY, then try again."
                                )
                            else:
                                st.error(f"Error generating response: {str(e)}")
                            if llm_provider == "Local (Ollama)":
                                st.warning(f"Is Ollama running locally? Did you pull the '{ollama_model}' model using `ollama pull {ollama_model}`?")
