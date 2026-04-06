# TechTrend Support AI - RAG Edition

AI-powered customer support assistant with:
- Web crawling for FAQ, terms, privacy, refund, and support pages
- RAG using OpenAI embeddings plus a local SQLite vector store
- LangGraph agent flow for history, retrieval, answering, and escalation
- SQLite long-term memory per user
- Static FAQ fallbacks from JSON config
- Human-in-the-loop escalation flow

---

## Project Structure

```text
PR-1/
|-- app.py
|-- requirements.txt
|-- .env
|-- config/
|   `-- defaults.json
|-- agent/
|   |-- state.py
|   |-- graph.py
|   `-- nodes.py
|-- utils/
|   |-- crawler.py
|   |-- embedder.py
|   `-- rag.py
`-- data/
    |-- memory.db
    `-- vector_store.db
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your OpenAI API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 4. Run the app

```bash
streamlit run app.py
```

---

## How It Works

### 1. Crawl a site

Paste a support or FAQ URL in the sidebar and click `Crawl`.

The crawler:
- Starts from the exact URL you enter
- Extracts readable text from the page
- Discovers related internal support links
- Collects FAQ, privacy, terms, refund, and support content

### 2. Build the knowledge base

Each crawled page is:
- Split into overlapping text chunks
- Embedded with OpenAI `text-embedding-3-small`
- Stored in a local SQLite-based vector store

### 3. Ask questions

The LangGraph agent flow is:
1. `fetch_history`
2. `retrieve_context`
3. `process_query`
4. `human_handoff` when escalation is needed

The assistant answers using:
- Escalation keywords for manual review cases
- Static FAQ shortcuts from config
- Retrieved documentation context
- OpenAI chat model for final responses

### 4. View sources

Answers can show source chips with the page title, type, and URL used for grounding.

---

## Notes

- The app now uses SQLite for both user memory and vector storage.
- Generated data inside `data/` is local and should not be committed.
- If you want a fresh knowledge base, use the `Reset KB` button and crawl again.

---

## Customization

Edit `config/defaults.json` to change:

- Model settings
- Retrieval size
- Chunk size and overlap
- Static FAQ answers
- Escalation keywords
- Fallback responses
- System prompt behavior
