import os
import json
import argparse
from tqdm import tqdm
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

def load_processed_files(state_file):
    if os.path.exists(state_file):
        with open(state_file, 'r', encoding='utf-8') as f:
            return set(json.load(f))
    return set()

def save_processed_files(state_file, processed_files):
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(list(processed_files), f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into Qdrant collection")
    parser.add_argument("--source", type=str, required=True, help="Path to directory containing PDFs")
    parser.add_argument("--collection", type=str, required=True, help="Name of the Qdrant collection to create/update")
    parser.add_argument("--db_path", type=str, default="./qdrant_db", help="Path to local Qdrant database")
    
    args = parser.parse_args()
    
    # Weryfikacja katalogu źródłowego
    if not os.path.isdir(args.source):
        print(f"Błąd: Katalog {args.source} nie istnieje!")
        return
        
    os.makedirs(args.db_path, exist_ok=True)
    state_file = os.path.join(args.db_path, f"{args.collection}_state.json")
    
    processed_files = load_processed_files(state_file)
    
    all_pdfs = []
    for directory, _, files in os.walk(args.source):
        for f in files:
            if f.lower().endswith('.pdf'):
                all_pdfs.append(os.path.relpath(os.path.join(directory, f), args.source))
                
    pdfs_to_process = [f for f in all_pdfs if f not in processed_files]
    
    print(f"Znaleziono {len(all_pdfs)} PDFów. Do przetworzenia w kolekcji '{args.collection}': {len(pdfs_to_process)}.")
    
    if not pdfs_to_process:
        print("Brak nowych plików. Kończę.")
        return
        
    print("Inicjalizacja modelu embeddings (HuggingFace)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    print(f"Łączenie z bazą Qdrant...")
    client = QdrantClient(path=args.db_path)
    
    # Mechanizm dynamicznego Tworzenia
    collections = client.get_collections().collections
    if not any(c.name == args.collection for c in collections):
        print(f"Tworzenie nowej kolekcji tematycznej: {args.collection}")
        client.create_collection(
            collection_name=args.collection,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    qdrant = QdrantVectorStore(
        client=client, 
        collection_name=args.collection, 
        embedding=embeddings
    )
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    for pdf_file in tqdm(pdfs_to_process, desc="Przetwarzanie dokumentów"):
        file_path = os.path.join(args.source, pdf_file)
        try:
            loader = PyMuPDFLoader(file_path)
            docs = loader.load()
            
            for doc in docs:
                doc.metadata['source_file'] = pdf_file
                
            chunks = text_splitter.split_documents(docs)
            qdrant.add_documents(chunks)
            
            processed_files.add(pdf_file)
            save_processed_files(state_file, processed_files)
            
        except Exception as e:
            print(f"\nBłąd podczas przetwarzania {pdf_file}: {e}")
            
    print("Zakończono pomyślnie!")

if __name__ == "__main__":
    main()
