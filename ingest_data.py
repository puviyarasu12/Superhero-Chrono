import requests
import json
import os
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DATA_URL = "https://cdn.jsdelivr.net/gh/akabab/superhero-api@0.3.0/api/all.json"
CHROMA_DIR = "./chroma_db"

def fetch_data():
    print("Fetching superhero data...")
    response = requests.get(DATA_URL)
    response.raise_for_status()
    return response.json()

def prepare_documents(data):
    print(f"Preparing {len(data)} documents...")
    documents = []
    
    for hero in data:
        # Create a rich text description for semantic search
        name = hero.get("name", "Unknown")
        bio = hero.get("biography", {})
        full_name = bio.get("fullName", "Unknown")
        aliases = ", ".join(bio.get("aliases", []))
        publisher = bio.get("publisher", "Unknown")
        alignment = bio.get("alignment", "Unknown")
        
        powerstats = hero.get("powerstats", {})
        stats_str = ", ".join([f"{k}: {v}" for k, v in powerstats.items()])
        
        appearance = hero.get("appearance", {})
        gender = appearance.get("gender", "Unknown")
        race = appearance.get("race", "Unknown")
        
        work = hero.get("work", {})
        occupation = work.get("occupation", "Unknown")
        base = work.get("base", "Unknown")
        
        connections = hero.get("connections", {})
        group_affiliation = connections.get("groupAffiliation", "Unknown")
        
        text_content = f"""
Character Name: {name}
Full Name: {full_name}
Aliases: {aliases}
Publisher: {publisher}
Alignment: {alignment}
Power Stats: {stats_str}
Appearance: {gender}, {race}
Occupation: {occupation}
Base of Operations: {base}
Group Affiliation: {group_affiliation}
"""
        # Get image URL
        images = hero.get("images", {})
        image_url = images.get("lg", images.get("md", ""))
        
        # Create metadata
        metadata = {
            "name": name,
            "image_url": image_url,
            "publisher": publisher,
            "alignment": alignment
        }
        
        doc = Document(page_content=text_content.strip(), metadata=metadata)
        documents.append(doc)
        
    return documents

def main():
    if os.path.exists(CHROMA_DIR):
        print(f"Vector DB already exists at {CHROMA_DIR}. Skipping ingestion.")
        return
        
    data = fetch_data()
    docs = prepare_documents(data)
    
    print("Initializing embedding model...")
    # all-MiniLM-L6-v2 is a small, fast model ideal for local usage
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Creating vector database... This may take a few minutes.")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    
    print("Data ingestion complete!")

if __name__ == "__main__":
    main()
