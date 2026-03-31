# 📚 Instrukcja Obsługi - Twój Prywatny RAG w PDF

Poniżej znajdziesz wszystkie najważniejsze komendy potrzebne do zarządzania lokalną bazą wektorową oraz uruchamiania asystenta, z którym przeglądasz swoje książki z plików PDF.

---

### 1. Inicjalizacja i Instalacja Zależności
Jeżeli brakuje Ci jakichś paczek, upewnij się, że przebywasz w swoim środowisku projektowym, a następnie zainstaluj najnowsze wymagane biblioteki:

```bash
pip install -r requirements.txt
# Lub używając poniższej komendy dla ręcznego załadowania poprawnego zestawu paczek:
pip install -U langchain langchain-community langchain-core langchain-qdrant qdrant-client streamlit langchain-huggingface pypdf
```

---

### 2. Wgrywanie Nowych Książek (PDF) Do Bazy
Do zasilania aplikacji nowymi dokumentami służy skrypt `ingest.py`. Przyjmuje on folder z plikami PDF, czyta je i zapisuje w lokalnej bazie wektorowej (w ukrytym folderze `qdrant_db`). Skrypt automatycznie zapamiętuje i ignoruje te dokumenty, które zostały wpisane przy poprzednich próbach.

**Główna komenda przetwarzająca i generująca bazę:**
```bash
python ingest.py --source "<Ścieżka-Do-Katalogu>" --collection "<Nazwa-Tematyki>"
```

**Przykład:**
```bash
python ingest.py --source "/user/pdf_folder" --collection "Informatyka"
```
* **`--source`**: wskazuje folder z plikami `.pdf` (nie wskazuje samego pliku, ale cały folder).
* **`--collection`**: to nazwa "działu" - np. `Informatyka` czy `Fizyka`. Pod tą nazwą ta dziedzina pojawi się do wyboru w aplikacji graficznej.

---

### 3. Uruchamianie Panelu z Asystentem
Rozmawianie z załadowanym skryptem oraz przeszukiwanie konkretnych baz odbywa się przez aplikację napisaną w języku Python i środowisku Streamlit. 

**Komenda do uruchomienia czatu w przeglądarce:**
```bash
python -m streamlit run app.py
```
*(Jeśli pierwsza komenda rzuci narzekaniem na brak ścieżki, pomiń element z modułem `python -m`, wpisując po prostu: `streamlit run app.py`).*

Wywołanie tej krótkiej komendy uruchomi serwer i z reguły samoistnie otworzy w domyślnej przeglądarce nową kartę (przeważnie na porcie: `http://localhost:8501`).

---

### 4. Pamiętaj - Aplikacja Wymaga Programu "Ollama"
Twoja aplikacja komunikuje się w tle (localhost:11434) z programem *Ollama*. Modele muszą być do niego pobrane wcześniej, bez nich Streamlit nie wygeneruje własnej odpowiedzi. Na stronie będziesz miał do wyboru to, co aktualnie zostało pobrane do systemu.

Aby zainstalować dodatkowy model, podczas gdy program Ollama działa w tray/tle, po prostu wpisz w osobnym panelu w terminalu:

```bash
ollama run llama3.1
```
```bash
ollama run mistral
```
To pobierze model Llama albo Mistral i pojawi się on po chwili z Twoim rozwijanym pasku interfejsu aplikacji Streamlit. Poza wymienionymi modelami w asystencie będziesz mógł przełączać modele dynamicznie bez re-startu serwera (na ten wybrany jako np. Ministral3).
