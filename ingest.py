import html
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


DATA_DIR = "data"
VECTOR_DB_DIR = "vectordb"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TITLE_INDEX_FILE = "title_index.json"


def clean_text(text):
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_medlineplus_xml(file_path, max_topics=None):
    tree = ET.parse(file_path)
    root = tree.getroot()

    documents = []

    for index, topic in enumerate(root.findall("health-topic")):
        if max_topics is not None and index >= max_topics:
            break

        if index % 50 == 0:
            print(f"Processing topic {index}...")

        title = clean_text(topic.attrib.get("title", ""))
        url = topic.attrib.get("url", "")
        topic_id = topic.attrib.get("id", "")
        language = topic.attrib.get("language", "")
        date_created = topic.attrib.get("date-created", "")

        summary = clean_text(topic.findtext("full-summary", default=""))

        also_called = []
        for alias in topic.findall("also-called"):
            if alias.text:
                also_called.append(clean_text(alias.text))

        group_names = []
        for group in topic.findall("group"):
            if group.text:
                group_names.append(clean_text(group.text))

        related_topics = []
        for related in topic.findall("related-topic"):
            if related.text:
                related_topics.append(clean_text(related.text))

        if not title or not summary:
            continue

        content = f"""
Title: {title}
Also Called: {", ".join(also_called)}
Groups: {", ".join(group_names)}
Related Topics: {", ".join(related_topics)}

Summary:
{summary}
""".strip()

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": str(file_path),
                    "title": title,
                    "title_normalized": normalize_text(title),
                    "aliases": also_called,
                    "aliases_normalized": [normalize_text(alias) for alias in also_called],
                    "url": url,
                    "topic_id": topic_id,
                    "language": language,
                    "date_created": date_created,
                },
            )
        )

    return documents


def load_xml_documents(data_dir):
    documents = []
    xml_files = list(Path(data_dir).glob("*.xml"))

    print(f"Looking for XML files in: {Path(data_dir).resolve()}")
    print(f"Found {len(xml_files)} XML file(s).")

    for xml_file in xml_files:
        print(f"Reading: {xml_file}")
        documents.extend(parse_medlineplus_xml(xml_file))

    return documents


def build_title_index(documents):
    title_index = {}

    for document in documents:
        metadata = document.metadata
        if metadata.get("language") != "English":
            continue

        canonical_title = metadata.get("title", "")
        entries = [canonical_title, *metadata.get("aliases", [])]

        for entry in entries:
            normalized = normalize_text(entry)
            if not normalized:
                continue

            title_index[normalized] = {
                "title": canonical_title,
                "url": metadata.get("url", ""),
                "topic_id": metadata.get("topic_id", ""),
                "content": document.page_content,
                "aliases": metadata.get("aliases", []),
            }

    return title_index


def save_title_index(title_index, vector_db_dir):
    output_path = Path(vector_db_dir) / TITLE_INDEX_FILE
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(title_index, file, ensure_ascii=True, indent=2)


def reset_vector_db(vector_db_dir):
    if os.path.exists(vector_db_dir):
        shutil.rmtree(vector_db_dir)
    os.makedirs(vector_db_dir, exist_ok=True)


def main():
    reset_vector_db(VECTOR_DB_DIR)

    documents = load_xml_documents(DATA_DIR)

    print(f"Extracted {len(documents)} document(s) from XML.")

    if not documents:
        print("No usable records found inside the XML files.")
        return

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
    )

    split_documents = text_splitter.split_documents(documents)
    print(f"Created {len(split_documents)} text chunks.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"local_files_only": True},
    )

    vectorstore = FAISS.from_documents(split_documents, embeddings)
    vectorstore.save_local(VECTOR_DB_DIR)
    save_title_index(build_title_index(documents), VECTOR_DB_DIR)

    print(f"Vector database created successfully in '{VECTOR_DB_DIR}'.")


if __name__ == "__main__":
    main()
