import json
import os
import re
import textwrap
from difflib import get_close_matches
from pathlib import Path

import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


VECTOR_DB_DIR = "vectordb"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TITLE_INDEX_FILE = "title_index.json"
MIN_ACCEPTABLE_SCORE = 0.45
SYMPTOM_HINTS = {
    "pain",
    "fever",
    "cough",
    "headache",
    "vomiting",
    "nausea",
    "rash",
    "diarrhea",
    "fatigue",
    "dizziness",
    "breathing",
    "swelling",
    "itching",
}
QUERY_NOISE_WORDS = {
    "what",
    "is",
    "are",
    "the",
    "a",
    "an",
    "about",
    "tell",
    "me",
    "define",
    "explain",
    "please",
    "do",
    "does",
    "how",
}
COMMON_QUERY_CORRECTIONS = {
    "vomitting": "vomiting",
    "vommiting": "vomiting",
    "vommitting": "vomiting",
    "hedache": "headache",
    "headace": "headache",
    "diabtes": "diabetes",
    "diabets": "diabetes",
    "feaver": "fever",
    "nausia": "nausea",
}
APP_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Source+Sans+3:wght@400;600;700&display=swap');

    :root {
        --bg: #ddd2bf;
        --card: rgba(232, 222, 207, 0.98);
        --card-strong: #e9dece;
        --ink: #141b24;
        --muted: #47515e;
        --accent: #0f766e;
        --accent-soft: #bfded8;
        --danger: #a61b1b;
        --danger-soft: #ead0cb;
        --border: rgba(20, 27, 36, 0.20);
        --shadow: 0 18px 40px rgba(20, 27, 36, 0.15);
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(15, 118, 110, 0.10), transparent 28%),
            radial-gradient(circle at top right, rgba(120, 86, 32, 0.12), transparent 24%),
            linear-gradient(180deg, #e6d9c7 0%, var(--bg) 100%);
        color: var(--ink);
        font-family: "Source Sans 3", sans-serif;
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    h1, h2, h3 {
        font-family: "Space Grotesk", sans-serif;
        color: var(--ink);
        letter-spacing: -0.02em;
    }

    .hero-shell {
        background: linear-gradient(135deg, rgba(230, 221, 206, 0.98), rgba(222, 233, 229, 0.97));
        border: 1px solid var(--border);
        border-radius: 28px;
        padding: 28px 30px;
        box-shadow: var(--shadow);
        margin-bottom: 1.2rem;
    }

    .hero-kicker {
        display: inline-block;
        font-size: 0.98rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--accent);
        background: var(--accent-soft);
        padding: 0.6rem 0.95rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }

    .hero-title {
        font-size: 4.2rem;
        line-height: 0.95;
        margin: 0 0 0.6rem 0;
        color: #0f1720;
    }

    .hero-title-row {
        display: flex;
        align-items: center;
        gap: 0.9rem;
        flex-wrap: wrap;
    }

    .hero-icon {
        font-size: 3.2rem;
        line-height: 1;
        filter: drop-shadow(0 6px 10px rgba(15, 23, 32, 0.12));
    }

    .hero-copy {
        font-size: 1.05rem;
        color: var(--muted);
        max-width: 58rem;
        margin: 0;
    }

    .quick-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 1rem 0 1.6rem 0;
    }

    .quick-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 1rem 1rem 0.95rem 1rem;
        box-shadow: 0 10px 24px rgba(24, 32, 43, 0.07);
    }

    .quick-card strong {
        display: block;
        font-family: "Space Grotesk", sans-serif;
        font-size: 1rem;
        margin-bottom: 0.3rem;
        color: var(--ink);
    }

    .quick-card span {
        color: var(--muted);
        font-size: 0.95rem;
    }

    .panel {
        background: var(--card-strong);
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 1.1rem 1.1rem 1rem 1.1rem;
        box-shadow: var(--shadow);
    }



    .panel-title {
        font-family: "Space Grotesk", sans-serif;
        font-size: 1rem;
        margin-bottom: 0.6rem;
    }

    .example-chip {
        display: inline-block;
        margin: 0.18rem 0.28rem 0.18rem 0;
        padding: 0.42rem 0.72rem;
        border-radius: 999px;
        background: #e7dfd2;
        color: var(--ink);
        font-size: 0.92rem;
        border: 1px solid rgba(24, 32, 43, 0.12);
    }

    .answer-shell {
        background: linear-gradient(180deg, rgba(232, 223, 208, 0.99), rgba(220, 230, 226, 0.98));
        border: 1px solid var(--border);
        border-radius: 26px;
        padding: 1.2rem 1.2rem 0.5rem 1.2rem;
        box-shadow: var(--shadow);
        margin-top: 0.35rem;
    }

    .alert-shell {
        background: var(--danger-soft);
        border: 1px solid rgba(166, 27, 27, 0.16);
        border-left: 6px solid var(--danger);
        border-radius: 18px;
        padding: 1rem 1rem 0.95rem 1rem;
        margin: 0.6rem 0 1rem 0;
        color: #6f1515;
    }

    .muted-note {
        color: var(--muted);
        font-size: 0.94rem;
    }

    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] div {
        color: #16202a !important;
    }

    [data-testid="stTextInput"] input {
        border-radius: 16px;
        border: 1px solid rgba(24, 32, 43, 0.14);
        background: rgba(235, 227, 213, 0.99);
        padding: 0.8rem 0.95rem;
        color: #111827 !important;
        font-weight: 600;
        box-shadow: inset 0 0 0 1px rgba(24, 32, 43, 0.06);
        caret-color: #0f766e;
    }

    [data-testid="stTextInput"] input::placeholder {
        color: #6b7280 !important;
        opacity: 1;
    }

    [data-testid="stTextInput"] > div {
        background: rgba(244, 238, 229, 0.98);
        border-radius: 18px;
    }

    [data-testid="stTextInput"] input:focus {
        border: 1px solid rgba(15, 118, 110, 0.65) !important;
        box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.14);
    }

    .stButton > button {
        border: none;
        border-radius: 16px;
        background: linear-gradient(135deg, #0f766e, #159a8f);
        color: white;
        font-weight: 700;
        font-family: "Space Grotesk", sans-serif;
        padding: 0.72rem 1.1rem;
        box-shadow: 0 12px 24px rgba(15, 118, 110, 0.22);
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #0d675f, #11877e);
    }

    [data-testid="stSidebar"] {
        background: rgba(228, 218, 202, 0.97);
        border-left: 1px solid rgba(20, 27, 36, 0.12);
    }

    @media (max-width: 900px) {
        .quick-grid {
            grid-template-columns: 1fr;
        }
        .hero-title {
            font-size: 2.7rem;
        }
    }
</style>
"""


def emergency_check(query: str):
    query = query.lower()
    emergency_keywords = [
        "chest pain",
        "difficulty breathing",
        "shortness of breath",
        "stroke",
        "fainting",
        "seizure",
        "heavy bleeding",
        "suicidal",
        "heart attack",
        "can't breathe",
    ]
    return any(keyword in query for keyword in emergency_keywords)


def normalize_text(text: str):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str):
    normalized = normalize_text(text)
    return set(normalized.split()) if normalized else set()


def classify_query(query: str):
    normalized = normalize_text(query)
    symptom_phrases = [
        "i have",
        "i am having",
        "what should i do",
        "my",
        "symptom",
        "suffering from",
    ]

    if any(phrase in normalized for phrase in symptom_phrases):
        return "symptom"

    if tokenize(normalized) & SYMPTOM_HINTS:
        return "symptom"

    return "topic"


def simplify_query(query: str):
    tokens = [token for token in normalize_text(query).split() if token not in QUERY_NOISE_WORDS]
    return " ".join(tokens).strip()


def correct_query_spelling(query: str):
    tokens = normalize_text(query).split()
    corrected_tokens = [COMMON_QUERY_CORRECTIONS.get(token, token) for token in tokens]
    return " ".join(corrected_tokens).strip()


def is_meaningful_partial_match(simplified_query: str, candidate_key: str):
    query_tokens = simplified_query.split()
    candidate_tokens = candidate_key.split()

    if not query_tokens or not candidate_tokens:
        return False

    if simplified_query == candidate_key:
        return True

    if len(candidate_key) < 4:
        return False

    if candidate_key in simplified_query or simplified_query in candidate_key:
        return True

    overlap = set(query_tokens) & set(candidate_tokens)
    return bool(overlap)


def find_fuzzy_title_match(query_text: str, title_index):
    if not query_text:
        return None

    keys = list(title_index.keys())
    matches = get_close_matches(query_text, keys, n=1, cutoff=0.88)
    if matches:
        return title_index[matches[0]]

    query_tokens = query_text.split()
    if len(query_tokens) == 1 and len(query_tokens[0]) >= 5:
        token_matches = get_close_matches(query_tokens[0], keys, n=1, cutoff=0.82)
        if token_matches:
            return title_index[token_matches[0]]

    return None


@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"local_files_only": True},
    )
    return FAISS.load_local(
        VECTOR_DB_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )


@st.cache_resource
def load_title_index():
    title_index_path = Path(VECTOR_DB_DIR) / TITLE_INDEX_FILE
    if not title_index_path.exists():
        return {}

    with title_index_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_exact_match_doc(match):
    return {
        "title": match.get("title", "Unknown"),
        "url": match.get("url", ""),
        "content": match.get("content", ""),
        "aliases": match.get("aliases", []),
        "match_reason": "exact_title_or_alias",
    }


def keyword_overlap_score(query, doc):
    query_tokens = tokenize(query)
    if not query_tokens:
        return 0.0

    searchable_parts = [
        doc.metadata.get("title", ""),
        " ".join(doc.metadata.get("aliases", [])),
        doc.page_content,
    ]
    doc_tokens = tokenize(" ".join(searchable_parts))

    overlap = query_tokens & doc_tokens
    return len(overlap) / len(query_tokens)


def rerank_results(query, results):
    reranked = []
    normalized_query = normalize_text(query)

    for doc, raw_score in results:
        if doc.metadata.get("language") != "English":
            continue

        title = normalize_text(doc.metadata.get("title", ""))
        aliases = {
            normalize_text(alias)
            for alias in doc.metadata.get("aliases", [])
            if alias
        }

        exact_match_bonus = 1.0 if normalized_query == title or normalized_query in aliases else 0.0
        overlap = keyword_overlap_score(query, doc)
        distance_penalty = 1 / (1 + float(raw_score))
        combined_score = (0.60 * exact_match_bonus) + (0.25 * overlap) + (0.15 * distance_penalty)
        reranked.append((combined_score, doc))

    reranked.sort(key=lambda item: item[0], reverse=True)
    return reranked


def get_context(query, vectorstore, title_index, k=4, fetch_k=12):
    normalized_query = normalize_text(query)
    corrected_query = correct_query_spelling(query)
    simplified_query = simplify_query(corrected_query)

    if normalized_query in title_index:
        return [build_exact_match_doc(title_index[normalized_query])], "exact_match"

    corrected_normalized = normalize_text(corrected_query)
    if corrected_normalized in title_index:
        return [build_exact_match_doc(title_index[corrected_normalized])], "corrected_exact_match"

    if simplified_query and simplified_query in title_index:
        return [build_exact_match_doc(title_index[simplified_query])], "simplified_exact_match"

    if simplified_query:
        partial_matches = [
            value
            for key, value in title_index.items()
            if is_meaningful_partial_match(simplified_query, key)
        ]
        if partial_matches:
            return [build_exact_match_doc(partial_matches[0])], "partial_title_match"

    fuzzy_match = find_fuzzy_title_match(simplified_query or corrected_normalized, title_index)
    if fuzzy_match:
        return [build_exact_match_doc(fuzzy_match)], "fuzzy_title_match"

    results = vectorstore.similarity_search_with_score(query, k=fetch_k)
    if corrected_query and corrected_query != query:
        results.extend(vectorstore.similarity_search_with_score(corrected_query, k=fetch_k))
    if simplified_query and simplified_query != normalized_query:
        results.extend(vectorstore.similarity_search_with_score(simplified_query, k=fetch_k))
    reranked = rerank_results(query, results)

    if not reranked or reranked[0][0] < MIN_ACCEPTABLE_SCORE:
        return [], "low_confidence"

    docs = [doc for _, doc in reranked[:k]]
    return docs, "semantic_search"


def get_doc_field(doc, field, default=""):
    if isinstance(doc, dict):
        return doc.get(field, default)
    return doc.metadata.get(field, default)


def get_doc_content(doc):
    if isinstance(doc, dict):
        return doc.get("content", "")
    return doc.page_content


def clean_sentence_block(text):
    return re.sub(r"\s+", " ", text).strip()


def parse_topic_content(content):
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    sections = {
        "title": "",
        "also_called": "",
        "groups": "",
        "related_topics": "",
        "summary": "",
    }

    in_summary = False
    summary_lines = []

    for line in lines:
        if line.startswith("Title:"):
            sections["title"] = line.removeprefix("Title:").strip()
        elif line.startswith("Also Called:"):
            sections["also_called"] = line.removeprefix("Also Called:").strip()
        elif line.startswith("Groups:"):
            sections["groups"] = line.removeprefix("Groups:").strip()
        elif line.startswith("Related Topics:"):
            sections["related_topics"] = line.removeprefix("Related Topics:").strip()
        elif line.startswith("Summary:"):
            in_summary = True
        elif in_summary:
            summary_lines.append(line)

    sections["summary"] = clean_sentence_block(" ".join(summary_lines))
    return sections


def split_summary_into_sections(summary):
    sentences = re.split(r"(?<=[.!?])\s+", summary.strip()) if summary else []
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]

    if not sentences:
        return {
            "description": "",
            "causes": "",
            "treatment": "",
            "prevention": "",
        }

    description = " ".join(sentences[:2])
    remaining = sentences[2:]

    cause_keywords = (
        "cause",
        "caused",
        "because",
        "risk",
        "spread",
        "develop",
        "due to",
        "related to",
        "more likely",
        "trigger",
        "triggers",
        "associated with",
    )
    treatment_keywords = (
        "treat",
        "treatment",
        "medicine",
        "medicines",
        "drug",
        "rest",
        "fluid",
        "doctor may",
        "antibiotic",
        "acetaminophen",
        "ibuprofen",
        "pain reliever",
        "pain relievers",
        "feel much better",
        "lifestyle changes",
        "ways to relax",
        "rest",
        "drink",
        "fluids",
        "self care",
    )
    prevention_keywords = (
        "prevent",
        "prevention",
        "avoid",
        "vaccine",
        "wash",
        "protect",
        "reduce risk",
        "healthy habits",
        "lifestyle",
        "sleep",
        "miss meals",
        "alcohol",
        "stress",
    )

    causes = [sentence for sentence in remaining if any(keyword in sentence.lower() for keyword in cause_keywords)]
    treatment = [sentence for sentence in remaining if any(keyword in sentence.lower() for keyword in treatment_keywords)]
    prevention = [sentence for sentence in remaining if any(keyword in sentence.lower() for keyword in prevention_keywords)]

    if not causes and len(sentences) >= 3:
        causes = [sentences[2]]

    if not treatment:
        treatment = [
            sentence
            for sentence in sentences
            if "feel much better" in sentence.lower() or "pain relievers" in sentence.lower()
        ]

    if not prevention:
        prevention = [
            sentence
            for sentence in sentences
            if any(keyword in sentence.lower() for keyword in ("lifestyle", "sleep", "miss meals", "alcohol", "stress"))
        ]

    return {
        "description": description,
        "causes": " ".join(causes[:2]),
        "treatment": " ".join(treatment[:2]),
        "prevention": " ".join(prevention[:2]),
    }


def build_structured_answer(query, docs, query_type):
    if not docs:
        return (
            "I could not find a confident match for that question in the medical dataset. "
            "Please try a more specific condition, symptom, or disease name."
        )

    top_doc = docs[0]
    title = get_doc_field(top_doc, "title", "Unknown")
    content = get_doc_content(top_doc)
    parsed = parse_topic_content(content)
    sections = split_summary_into_sections(parsed["summary"])

    description = textwrap.shorten(
        sections["description"] or parsed["summary"] or content,
        width=700,
        placeholder="...",
    )
    causes = textwrap.shorten(
        sections["causes"] or "The exact cause depends on the specific condition and the person's situation.",
        width=500,
        placeholder="...",
    )
    treatment = textwrap.shorten(
        sections["treatment"] or "Treatment depends on the underlying cause. Supportive care and advice from a qualified clinician may be needed.",
        width=500,
        placeholder="...",
    )
    prevention = textwrap.shorten(
        sections["prevention"] or "Prevention depends on the condition. General measures include healthy habits, avoiding known risks, and following medical advice.",
        width=450,
        placeholder="...",
    )

    aliases = parsed["also_called"] or ", ".join(get_doc_field(top_doc, "aliases", []))
    related_topics = parsed["related_topics"] or "Not specifically listed in the retrieved topic."

    causes_header = "Possible Causes" if query_type == "symptom" else "Causes"
    treatment_header = "What You Can Do" if query_type == "symptom" else "Treatment"

    return f"""
Here is educational information related to **{title}** based on the medical dataset.

### Description
{description}

### {causes_header}
{causes}

### {treatment_header}
{treatment}

### Prevention
{prevention}

### Related Information
Also called: {aliases or "No alternate names listed."}

Related topics: {related_topics}

### When to See a Doctor
If symptoms are severe, getting worse, unusual, or you are unsure about the condition, please consult a qualified doctor. For urgent symptoms such as chest pain, breathing difficulty, severe bleeding, sudden weakness, confusion, seizure, or signs of stroke, seek immediate medical care.

### Sources Used
1. {title}
"""


def build_chat_response(query, docs, query_type, retrieval_mode, is_emergency):
    pass


def render_hero():
    st.markdown(
        """
        <section class="hero-shell">
            <div class="hero-kicker">Medical Knowledge Assistant</div>
            <div class="hero-title-row">
                <div class="hero-icon">🩺</div>
                <h1 class="hero-title">Healthcare Chatbot</h1>
            </div>
            <p class="hero-copy">
                Ask about symptoms, conditions, or basic next steps. The assistant searches a MedlinePlus-based knowledge
                base and returns structured educational guidance in plain English.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_quick_cards():
    st.markdown(
        """
        <div class="quick-grid">
            <div class="quick-card">
                <strong>Ask by symptom</strong>
                <span>Examples: headache, vomiting, fever, cough</span>
            </div>
            <div class="quick-card">
                <strong>Ask by condition</strong>
                <span>Examples: diabetes, asthma, migraine, anemia</span>
            </div>
            <div class="quick-card">
                <strong>Get structured output</strong>
                <span>Description, causes, treatment, prevention, and red flags</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Medical Healthcare Chatbot",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## About")
        st.markdown(
            "This app searches a MedlinePlus-based medical dataset and returns educational summaries."
        )
        st.markdown("## Safety")
        st.markdown(
            "- It is not a diagnosis tool\n"
            "- Emergency terms trigger urgent care guidance\n"
            "- Medicine advice should be confirmed with a clinician or pharmacist"
        )
        st.markdown("## Best Results")
        st.markdown(
            "- Use simple terms like headache or diabetes\n"
            "- You can also ask full questions\n"
            "- Common typos are handled automatically"
        )

    render_hero()
    render_quick_cards()

    if not os.path.exists(VECTOR_DB_DIR):
        st.error("Vector database not found. Run ingest.py first.")
        return

    vectorstore = load_vectorstore()
    title_index = load_title_index()

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Enter Your Health Query")
    st.markdown(
        '<div class="muted-note">Educational use only. For severe or rapidly worsening symptoms, seek immediate medical care.</div>',
        unsafe_allow_html=True,
    )
    user_query = st.text_input(
        "Enter your medical question:",
        placeholder="Examples: fever | vomiting | What is diabetes?",
        label_visibility="collapsed",
    )
    ask_clicked = st.button("Search Medical Topic", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if ask_clicked and user_query:
        is_emergency = emergency_check(user_query)

        if is_emergency:
            st.markdown(
                """
                <div class="alert-shell">
                    <strong>This may be an emergency.</strong><br/>
                    Please seek immediate medical attention or contact local emergency services right away.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.spinner("Searching medical knowledge base..."):
            query_type = classify_query(user_query)
            docs, retrieval_mode = get_context(user_query, vectorstore, title_index)
            answer = build_structured_answer(user_query, docs, query_type)

        st.markdown('<div class="answer-shell">', unsafe_allow_html=True)
        st.subheader("Answer")
        st.markdown(answer)

        if retrieval_mode in {
            "exact_match",
            "corrected_exact_match",
            "simplified_exact_match",
            "partial_title_match",
            "fuzzy_title_match",
        }:
            st.caption("Matched directly to a topic title or alias.")
        elif retrieval_mode == "low_confidence":
            st.caption("No confident topic match was found, so no answer was generated.")

        st.subheader("Retrieved Sources")
        for doc in docs:
            title = get_doc_field(doc, "title", "Unknown")
            url = get_doc_field(doc, "url", "")
            st.write(title)
            if url:
                st.write(url)
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
