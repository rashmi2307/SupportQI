# 💬 SupportQI: AI-Powered Customer Support Agent & Portal

<div align="center">
  <p><strong>Agentic Customer Support Platform powered by LangGraph, Grounded RAG, FastAPI, SQLite & Streamlit.</strong></p>

  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
  ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
  ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
  ![Google Gemini](https://img.shields.io/badge/Google_Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)
  ![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6F00?style=for-the-badge)
  ![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
</div>

---

## 📖 Project Overview

**SupportQI** is a full-stack AI customer support system built to **act safely, not just generate text**. Using a **LangGraph** state machine, it classifies customer intent into dedicated workflows, answers policy and product questions from PDFs with page-level citations, enforces strict customer-ownership and confirmation guardrails on database actions, and separates AI orchestration behind a **FastAPI** backend consumed by a **Streamlit** portal.

---

## ✨ Key Capabilities

- **Intent-Driven Workflows** – Routes queries into knowledge retrieval, order tracking, complaint handling, or human escalation using structured LLM output.
- **Grounded RAG with Citations** – Searches indexed support PDFs in ChromaDB, cites exact document names and page numbers, and falls back safely when no reliable match exists.
- **Strict Ownership Enforcement** – Validates order IDs and scopes every lookup to the active customer ID so users can never view or probe another customer's order.
- **Smart Follow-Ups & Confirmation Gates** – Prompts for missing details (like an order ID on delayed-order complaints) and requires explicit user confirmation before logging cancellation or refund requests.
- **Persistent Ticket Lifecycle** – Generates sequential support tickets (`TKT001`, `TKT002`, ...) in SQLite with transactional integrity.
- **Decoupled REST API & Admin Portal** – Separates the Streamlit UI from AI/database logic via FastAPI, with both a customer chat interface and a live admin ticket dashboard.

---

## 🎨 Portal Experience

- **Customer Support Chat** – Conversational interface with workflow badges, expandable PDF citations, 3-column order status cards, ticket confirmations, and escalation alerts.
- **Interactive Guardrails** – One-click **Confirm** / **Cancel** controls for refund and cancellation requests, plus multi-turn order ID follow-up handling.
- **Admin Dashboard** – Live KPI metrics (Total, Open, Escalated, Resolved), filterable ticket table, and direct order/ticket lookup and creation tools.
- **Demo Session Switcher** – Switch between demo customers (`CUST100`, `CUST101`, `CUST102`) in the sidebar to test strict ownership live, plus upload and index new PDFs.

---

## 🧠 Engineering Highlights

- **Stateful Orchestration over Prompt Chaining**: Modeled as a LangGraph `StateGraph` with typed shared state and conditional routing rather than ad-hoc `if/else` LLM calls.
- **Deterministic Security Guardrails**: Input validation, cross-customer isolation, missing-field detection, and confirmation gates are enforced in Python node/database logic—not left to LLM discretion.
- **Zero-Coupling Frontend**: Streamlit acts purely as an HTTP client (`httpx`) to FastAPI, making the agent independently testable and ready for any web/mobile client.
- **Offline-Testability by Design**: Dependency injection across the classifier, RAG retriever, SQLite store, and API client enables **63 fast, deterministic tests** covering every layer without requiring live API keys.

---

## 🏗️ Architecture Diagram

![SupportQI Architecture](assets/architecture.svg)

---

## 🔄 Example Flows

1. **Knowledge Question**: *"What is your return policy?"* → Retrieves relevant PDF chunks from ChromaDB and replies with document/page citations.
2. **Order Lookup**: `CUST100` asks *"Where is my order ORD1024?"* → Verified against `CUST100` and returns `Laptop (Shipped)`. Asking for `CUST101`'s `ORD1025` is denied without leaking data.
3. **Incomplete Complaint**: *"I want to raise a complaint about my delayed order."* → Asks for the missing order ID → Customer replies `ORD1024` → Ticket is saved to SQLite and confirmed with its ID.
4. **Refund Request**: *"Give me a refund for ORD1024"* → Pauses for confirmation → On approval, logs a review ticket while keeping automated refunds disabled.

---

## 📂 Project Structure

```text
SupportQI/
├── agent/                # LangGraph state, nodes, tools, conditional routing & graph
├── app/                  # Streamlit portal UI & FastAPI HTTP client
├── assets/               # Architecture diagram SVG
├── backend/              # FastAPI app, schemas & REST routes (/chat, /orders, /tickets, /health)
├── data/knowledge_base/  # Support PDFs (FAQ, product info, return & shipping policies)
├── database/             # SQLite connection, schema seeding & access-controlled queries
├── rag/                  # PDF chunking, Gemini embeddings, ChromaDB store & retriever
├── tests/                # 63 unit, API, database, RAG & Streamlit AppTest suites
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

- **AI & Orchestration**: LangGraph, LangChain Core, Google Gemini (`gemini-2.5-flash` & `gemini-embedding-001`)
- **Vector Search**: ChromaDB, PyPDF
- **Backend & Data**: FastAPI, Uvicorn, Pydantic v2, SQLite
- **Frontend & Testing**: Streamlit, `httpx`, Python `unittest`

---

## ⚙️ Installation & Usage

### 1. Create & Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies & Configure `.env`

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_google_api_key_here
```

### 3. Ingest Knowledge-Base PDFs

```powershell
.venv\Scripts\python.exe -m rag.ingestion
```

### 4. Start the Application (Two Terminals)

> [!TIP]
> Running via `.venv\Scripts\python.exe -m ...` avoids Windows Application Control blocks on standalone `.exe` launchers.

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000/docs`):**
```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

**Terminal 2 — Streamlit Portal (`http://localhost:8501`):**
```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

*(On macOS/Linux with the venv activated, you can run `python -m uvicorn backend.main:app --reload` and `python -m streamlit run app/streamlit_app.py`.)*

---

## 🎯 Demo Accounts

SQLite initializes automatically with seeded customers and orders for testing strict ownership:

| Customer | Seeded Orders |
| :--- | :--- |
| `CUST100` | `ORD1024` (Laptop — Shipped), `ORD1026` (Keyboard — Processing) |
| `CUST101` | `ORD1025` (Headphones — Delivered), `ORD1028` (Webcam HD — Out for Delivery) |
| `CUST102` | `ORD1027` (27-inch Monitor — Delayed), `ORD1029` (Ergonomic Mouse — Cancelled) |

---

## 🧪 Running Tests

Run all **63 tests** across RAG, agent orchestration, SQLite operations, FastAPI routes, and Streamlit UI:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## ⚠️ MVP Scope Note

> [!NOTE]
> Automated monetary refunds and order mutations are **intentionally disabled** in this MVP. Refund and cancellation requests require explicit confirmation and create review tickets for human support instead.

---

## 🔮 Future Improvements

- **Authentication & RBAC** – Replace demo customer selection with JWT/OAuth login and role-based admin access.
- **Persistent Thread Memory** – Add a LangGraph checkpointer for multi-turn conversation persistence across browser sessions.
- **Production Database & Live Carriers** – Migrate SQLite to PostgreSQL and connect live shipping/payment webhooks.
- **Container Deployment** – Package backend and frontend with Docker for cloud deployment.

---

## 📄 License

This project is provided for portfolio and educational purposes. All rights are reserved by the author.