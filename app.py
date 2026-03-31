import streamlit as st
import os
import requests
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Konfiguracja
DB_PATH = "./qdrant_db"
OLLAMA_MODEL = "ministral3" 

st.set_page_config(page_title="📚 RAG Ebook Assistant", layout="wide")
st.title("📚 Twoja Tematyczna Baza Wiedzy")

@st.cache_resource
def get_collections():
    if not os.path.exists(DB_PATH):
        return []
    client = QdrantClient(path=DB_PATH)
    try:
        collections = client.get_collections().collections
        return [c.name for c in collections]
    except Exception:
        return []

@st.cache_resource
def get_vectorstore(collection_name):
    # Wczytywanie przestrzeni wektorowej
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    client = QdrantClient(path=DB_PATH)
    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings
    )

@st.cache_data(ttl=60)
def get_ollama_models():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            models = response.json().get("models", [])
            return [model["name"] for model in models]
    except Exception:
        pass
    return [OLLAMA_MODEL]

@st.cache_resource
def get_llm(model_name):
    # Połączenie z modelem Ollama
    return Ollama(model=model_name)

# Pobranie dostępnych kolekcji
available_collections = get_collections()

if not available_collections:
    st.warning("Nie znaleziono żadnych baz w bazie Qdrant. Użyj najpierw skryptu `ingest.py`, aby przetworzyć jakieś PDFy i stworzyć np. bazę IT!")
    st.info("💡 Gdy wgrasz dane przez konsolę, odśwież tę stronę (F5)")
    st.stop()

# Pasek boczny z wyborem kolekcji
with st.sidebar:
    st.header("⚙️ Ustawienia Bazy")
    selected_collection = st.selectbox(
        "Wybierz tematykę z jakiej chcesz czerpać wiedzę (Kolekcję):",
        options=available_collections
    )
    
    st.markdown("---")
    st.header("🤖 Ustawienia Modelu")
    available_models = get_ollama_models()
    
    default_index = 0
    if "selected_model" in st.session_state and st.session_state.selected_model in available_models:
        default_index = available_models.index(st.session_state.selected_model)
    elif OLLAMA_MODEL in available_models:
        default_index = available_models.index(OLLAMA_MODEL)

    selected_model = st.selectbox(
        "Wybierz model Ollama (lokalny):",
        options=available_models,
        index=default_index
    )
    st.session_state.selected_model = selected_model
    
    st.markdown("---")
    st.markdown(
        "**Dodawanie nowych książek:**\n\n"
        "W terminalu wpisz komendę:\n\n"
        "`python ingest.py --source /katalog/z/PDF --collection WybranaNazwa`"
    )

# Inicjalizacja chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Zmiana kolekcji - reset czatu żeby nie powielać narracji
if "current_collection" not in st.session_state or st.session_state.current_collection != selected_collection:
    st.session_state.messages = []
    st.session_state.current_collection = selected_collection

# Wyświetlanie pełnej historii czatu
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Pokaż źródła z jakich skorzystano:"):
                for src in msg["sources"]:
                    st.write(f"- {src}")

# Wpisywanie wiadomości
if prompt := st.chat_input(f"Zadaj pytanie (przeszukana zostanie tematyka: {selected_collection})..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Szukam odpowiednich fragmentów w książkach i zastanawiam się..."):
            try:
                vectorstore = get_vectorstore(selected_collection)
                retriever = vectorstore.as_retriever(search_kwargs={"k": 5}) # Ile fragmentów tekstu brać (można zwiększyć by widzieć szerzej)
                llm = get_llm(selected_model)
                
                # System prompt wspierany RAGiem
                system_prompt = (
                    "Jesteś inteligentnym i pomocnym asystentem. "
                    "Twoim zadaniem jest udzielenie wyczerpującej i bardzo dokładnej odpowiedzi na pytanie użytkownika, OPPIERAJĄC SIĘ WYŁĄCZNIE na dostarczonym poniżej kontekście pochodzącym z Twojej bazy książek.\n\n"
                    "Oto dostępne fragmenty wiedzy z książek:\n"
                    "---------------------\n"
                    "{context}\n"
                    "---------------------\n"
                    "Zawsze odpowiadaj w języku polskim. Jeśli dostarczony kontekst nie zawiera odpowiedzi na pytanie, powiedz wprost, że nie wiesz biorąc pod uwagę dostępne zasoby, zamiast zmyślać z własnej wiedzy treningowej."
                )
                
                prompt_template = ChatPromptTemplate.from_messages([
                    ("system", system_prompt),
                    ("human", "{input}"),
                ])
                
                question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
                rag_chain = create_retrieval_chain(retriever, question_answer_chain)
                
                response = rag_chain.invoke({"input": prompt})
                
                answer_text = response["answer"]
                source_documents = response.get("context", [])
                
                # Lista unikalnych źródeł (żeby na ekranie nie wypisywało tej samej książki 10 razy, tylko listę)
                unique_sources = set()
                for doc in source_documents:
                    if 'source_file' in doc.metadata:
                        unique_sources.add(doc.metadata['source_file'])
                
                source_list = list(unique_sources)
                
                st.markdown(answer_text)
                
                if source_list:
                    with st.expander("📚 Pokaż źródła z bazy:"):
                        for src in source_list:
                            st.write(f"- {src}")
                            
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "sources": source_list
                })
                
            except Exception as e:
                st.error(f"Wystąpił błąd podczas generowania odpowiedzi: {e}")
