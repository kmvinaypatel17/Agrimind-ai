# 🌱 AgriMind AI
### Agentic RAG-Powered Intelligent Crop Recommendation System

AgriMind AI is an intelligent agricultural decision-support platform that combines **Machine Learning, Retrieval-Augmented Generation (RAG), and Agentic AI** to provide context-aware crop recommendations and agricultural insights.

The system integrates a Random Forest-based crop prediction model with a hybrid RAG pipeline and a LangGraph-powered multi-agent workflow. It enables users to obtain crop recommendations, explore agricultural knowledge, retrieve relevant information from documents, and interact with an AI-powered agricultural assistant.

---

## 🚀 Key Features

### 1. Machine Learning-Based Crop Recommendation
- Predicts suitable crops using soil and climatic parameters.
- Uses a Random Forest Classifier for crop prediction.
- Provides Top-3 crop recommendations with probability scores.
- Generates prediction explanations based on crop feature ranges.
- Includes input-range validation and agricultural warnings.

**Input Parameters:**
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

### 2. Hybrid RAG Pipeline
- Supports agricultural knowledge ingestion from PDF, DOCX, TXT, and Markdown documents.
- Performs document extraction, cleaning, and text chunking.
- Generates semantic embeddings using Sentence Transformers.
- Uses FAISS for vector similarity search.
- Integrates BM25 for keyword-based retrieval.
- Combines retrieval results using Reciprocal Rank Fusion (RRF).
- Applies Cross-Encoder reranking for improved retrieval relevance.
- Provides source-grounded responses with document citations.

### 3. Agentic AI Workflow
Built using LangGraph, the system implements a multi-stage agent workflow:

- **Planner:** Understands user queries and determines the required actions.
- **Human Approval:** Requests permission before executing external tools.
- **Researcher:** Retrieves relevant knowledge and executes approved tools.
- **Analyst:** Generates responses using the collected evidence.
- **Reviewer:** Evaluates answer quality and grounding.
- **Revision:** Allows an additional generation attempt when required.
- **Memory:** Maintains conversation history.

### 4. External Tool Integration
- Weather information using Open-Meteo.
- Web search using DDGS.
- LLM integration through Ollama (Llama 3.1) and Google Gemini.

### 5. Application Interface and API
- Interactive Streamlit interface.
- FastAPI backend for prediction and conversational endpoints.
- Agricultural document upload and knowledge retrieval.
- Human-in-the-loop approval interactions.

---

## 🏗️ System Architecture

```text
             USER INPUT
                  |
        +---------+---------+
        |                   |
   CROP INPUT          USER QUERY
        |                   |
        v                   v
  RANDOM FOREST       LANGGRAPH AGENTS
   CLASSIFIER                |
        |              +-----+------+
        |              |            |
        |           PLANNER      APPROVAL
        |              |            |
        |              +-----+------+
        |                    |
        |                RESEARCHER
        |                    |
        |              HYBRID RAG
        |                    |
        |          +---------+---------+
        |          |         |         |
        |         FAISS     BM25    EXTERNAL
        |          |         |       TOOLS
        |          +----+----+
        |               |
        |          RERANKING
        |               |
        |            ANALYST
        |               |
        |            REVIEWER
        |               |
        +--------+------+
                 |
          RESULTS / RESPONSE
                 |
          STREAMLIT UI
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, Random Forest |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Agent Framework | LangGraph |
| LLMs | Llama 3.1, Google Gemini |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector Search | FAISS |
| Keyword Retrieval | BM25 |
| Reranking | Cross-Encoder |
| Database | SQLite |
| Backend | FastAPI |
| Frontend | Streamlit |
| Weather API | Open-Meteo |
| Web Search | DDGS |
| Deployment | Docker, Docker Compose |

---

## 📂 Project Structure

```text
AgriMind-AI/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── Crop_recommendation.csv
│
├── eval/
│   └── Retrieval evaluation
│
├── knowledge/
│   └── crops.md
│
├── notebooks/
│   └── eda.ipynb
│
├── src/
│   ├── agents/
│   │   ├── llm.py
│   │   ├── graph.py
│   │   └── tools.py
│   │
│   ├── api/
│   │   └── main.py
│   │
│   ├── data/
│   │   └── load_data.py
│   │
│   ├── models/
│   │   ├── train_model.py
│   │   └── predict.py
│   │
│   ├── rag/
│   │   ├── ingest.py
│   │   └── store.py
│   │
│   └── utils/
│       └── preprocessing.py
│
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites
- Python 3.10 or higher
- Git
- Ollama (if using the local LLM)
- Required API credentials for optional external services

### 1. Clone the Repository

```bash
git clone https://github.com/kmvinaypatel17/Agrimind-ai.git
cd Agrimind-ai
```

### 2. Create a Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure LLM

For local inference using Ollama, install Ollama and pull the supported model:

```bash
ollama pull llama3.1
```

Keep the Ollama service running.

For Google Gemini, configure the required API key through environment variables according to the project configuration.

### 5. Train the Crop Recommendation Model

```bash
python -m src.models.train_model
```

### 6. Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

### 7. Run the FastAPI Backend

```bash
uvicorn src.api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 📊 Dataset

The project uses a crop recommendation dataset containing 2,200 records across 22 crop categories.

| Parameter | Details |
|---|---|
| Total Records | 2,200 |
| Crop Categories | 22 |
| Input Features | 7 |
| Target Variable | Crop Label |
| Missing Values | 0 |

The dataset includes soil nutrient levels and climatic parameters used to train the Random Forest classification model.

---

## 🔍 Retrieval Pipeline

The RAG architecture combines multiple retrieval strategies to improve agricultural knowledge retrieval.

1. Document ingestion and preprocessing.
2. Text chunking with overlap.
3. Embedding generation using Sentence Transformers.
4. Semantic retrieval using FAISS.
5. Keyword retrieval using BM25.
6. Result fusion using Reciprocal Rank Fusion.
7. Cross-Encoder reranking.
8. Context-grounded answer generation using an LLM.

---

## 🔮 Future Enhancements

- Integration of real-time agricultural market prices.
- Location-specific weather forecasting and irrigation recommendations.
- Plant disease identification using computer vision.
- IoT-based soil monitoring.
- Multilingual agricultural assistance.
- More extensive evaluation using real-world agricultural data.
- Improved crop recommendation using additional soil and environmental parameters.

---

## 👨‍💻 Developer

**K M Vinay Patel**

B.E. – Artificial Intelligence and Machine Learning
.....
If you find this project interesting, consider giving the repository a star!

**AgriMind AI – Bringing Machine Learning, Retrieval-Augmented Generation, and Agentic AI into Smart Agriculture.**
