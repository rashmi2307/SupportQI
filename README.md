Virtual Environment Creation
python -m venv .venv
.venv\Scripts\activate.bat

Install Requirements
python -m pip install -r requirements.txt
python.exe -m pip install --upgrade pip

PDF document ingestion
1. Add GOOGLE_API_KEY to the project .env file 
2. Run: python -m rag.ingestion

The ingestion command loads each PDF in data/knowledge_base with LangChain's
PyPDFLoader, extracts page text and metadata, and splits it into 1,000-character
chunks with 200 characters of overlap. LangChain's Google GenAI embedding model
converts each chunk into a vector. Chroma saves the vector, original chunk text,
and page/source metadata in .chroma_db so the knowledge base persists across runs.
Chunk IDs are stable, so rerunning ingestion does not add duplicate unchanged
chunks. To run ingestion tests without a Google API key, run:
python -m unittest discover -s tests -p test_rag.py

Validation run
The focused RAG test suite was also run with the project virtual environment:
.venv\Scripts\python.exe -m unittest discover -s tests -p test_rag.py

The validation run completed with 5 tests passing.

Standalone RAG interface
Run the customer-facing RAG interface from the project root:
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py

The interface lets you index the existing PDFs in data\knowledge_base, upload
and index additional PDFs, ask a question, and view the answer with PDF/page
source references. Questions outside the knowledge base display the safe
"I cannot find a reliable answer in the uploaded documents." response.

Full SupportQI Portal (FastAPI + LangGraph + SQLite + Streamlit)
1. Start the FastAPI backend (Terminal 1):
.venv\Scripts\python.exe -m uvicorn backend.main:app --reload

2. Start the Streamlit frontend (Terminal 2):
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py

The portal includes:
- Customer Support Chat: policy/product RAG answers with PDF citations, strict-ownership order tracking, multi-turn complaint ticket creation, refund/cancellation confirmation gates, and human escalation status.
- Admin Dashboard: live SQLite support ticket metrics, filtered ticket table, direct order lookup, and direct ticket lookup/creation.

Run the full test suite:
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v