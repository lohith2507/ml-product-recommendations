# 🧠 AI-Based Product Recommendation System

An AI-powered e-commerce recommendation engine combining **Collaborative Filtering** (Surprise SVD), **Content-Based Filtering** (TF-IDF), and **LLM-Powered Hybrid Recommendations** (Groq Llama 3.1, with optional NVIDIA Llama 3.3 fallback) — with a premium dark-mode web dashboard, analytics, and AI chatbot.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green)
![Surprise](https://img.shields.io/badge/Surprise-SVD-purple)
![Groq](https://img.shields.io/badge/Groq-Llama_3.1-orange)

## 🖥️ Walkthrough Demo
Below is a demonstration showing how the recommendation system and user dashboard work:

![RecommendAI Walkthrough](demo.webp)

1. **User Personalization**: Selecting a user from the navbar dropdown loads their personalized collaborative filtering recommendations.
2. **Algorithm Comparison**: Users can switch between Collaborative Filtering (matrix factorization), Content-Based (text similarity), and AI Hybrid (LLM re-ranking) algorithms dynamically.
3. **Analytics Dashboard**: Real-time click-through rate (CTR) charts compare the performance of each algorithm.
4. **AI Shopping Chatbot**: An interactive chatbot widget allows conversational product discovery, fetching relevant recommendations on the fly.
5. **Marketing Campaign Generator**: Admins can generate highly tailored marketing copy based on the user's purchase history and profile.

## ✨ Features

- **🤝 Collaborative Filtering** — SVD matrix factorization with GridSearchCV hyperparameter tuning
- **📝 Content-Based Filtering** — TF-IDF vectorization with cosine similarity
- **🔎 Semantic Search** — FAISS + Sentence Transformers for natural-language product lookup
- **🧠 AI Hybrid Recommender** — LLM re-ranking with personalized explanations (Groq Llama 3.1, NVIDIA Llama 3.3 fallback)
- **🛒 "Also Bought" Recommendations** — Co-purchase pattern detection
- **💬 AI Shopping Chatbot** — Conversational product discovery powered by the same Groq/NVIDIA LLM stack
- **📊 Analytics Dashboard** — CTR tracking, algorithm comparison charts
- **🧪 A/B Testing** — Statistical significance testing between algorithms
- **🌙 Premium Dark UI** — Glassmorphism design with smooth animations

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up Environment
Create a `.env` file in the repo root (it is gitignored, so keep keys out of commits). At least one LLM key is required for hybrid recommendations and the chatbot:

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Recommended | Groq API key (default model: `llama-3.1-8b-instant`) |
| `NVIDIA_API_KEY` | Optional | NVIDIA NIM key; used when Groq is unset or errors (model: `meta/llama-3.3-70b-instruct`) |

```
GROQ_API_KEY=your_groq_api_key_here
# NVIDIA_API_KEY=your_nvidia_api_key_here
```

### 3. Generate Data & Train Models
```bash
python setup_data.py
python train_models.py
```

### 4. Build the Semantic Vector Index (optional but recommended)
Builds a FAISS index over product text so `/api/search/semantic` works. Requires the DB from step 3; the first run downloads the embedding model.
```bash
python setup_vector_db.py
```

This writes `products_text.index` (gitignored, via `*.index`) and `products_vector_map.json` (the FAISS-row-to-`product_id` mapping) at the repo root. Re-run it after regenerating product data.

### 5. Start the Server
```bash
uvicorn app:app --reload --port 8000
```

If port 8000 is already in use, pass a different `--port` value and open that port instead.

### 6. Open Dashboard
Once Uvicorn logs that application startup is complete, visit [http://localhost:8000](http://localhost:8000)

Interactive Swagger API docs are available at [http://localhost:8000/docs](http://localhost:8000/docs)

## 🧪 Run the Tests

The tests in `tests/` use a temporary SQLite database and stub out Firestore, Pub/Sub, BigQuery and Vertex, so no API keys are needed:

```bash
pip install pytest
python -m pytest tests/
```

## 📂 Project Structure

```
ml-product-recommendations/
├── app.py                    # FastAPI main application
├── setup_data.py             # Synthetic dataset generator
├── setup_vector_db.py        # FAISS semantic index builder
├── train_models.py           # Model training orchestrator
├── generate_finetuning_data.py  # Review → chat dataset for fine-tuning
├── finetune_colab.ipynb      # Unsloth Colab notebook (Llama 3.1 8B)
├── finetune_dataset.jsonl    # Generated fine-tuning chat dataset
├── demo.webp                 # Walkthrough demo animation
├── ARCHITECTURE.md           # Architecture notes
├── dataset/
│   └── amazon_categories.csv # Category seed data
├── requirements.txt          # Python dependencies
├── database/
│   ├── models.py             # SQLite schema & connection manager
│   └── __init__.py
├── recommenders/
│   ├── collaborative.py      # Surprise SVD engine
│   ├── content_based.py      # TF-IDF engine
│   ├── semantic.py           # FAISS semantic search
│   ├── llm_hybrid.py         # Groq LLM hybrid engine
│   ├── ab_testing.py         # A/B testing engine
│   └── __init__.py
├── api/
│   ├── routes.py             # REST API endpoints
│   ├── schemas.py            # Pydantic models
│   └── __init__.py
├── static/
│   ├── css/styles.css        # Premium dark glassmorphism UI
│   └── js/
│       ├── app.js            # Main app logic
│       ├── recommendations.js # Product card rendering
│       ├── chatbot.js        # AI chatbot widget
│       └── analytics.js      # Chart.js analytics
└── templates/
    └── index.html            # Dashboard template
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/users` | List users (`?limit=`, max 200) |
| `GET` | `/api/users/{id}` | User profile |
| `GET` | `/api/products` | Browse products (`?category=&search=&page=&limit=`) |
| `GET` | `/api/products/categories/list` | Product categories with counts |
| `GET` | `/api/search/semantic` | Semantic product search (`?q=...`) |
| `POST` | `/api/search/visual` | Visual product search (image upload) |
| `GET` | `/api/products/{product_id}` | Single product detail |
| `GET` | `/api/products/{product_id}/summary` | LLM review summary (pros/cons) |
| `GET` | `/api/recommend/collaborative/{user_id}` | CF recommendations (`?n=`, max 50) |
| `GET` | `/api/recommend/content/{user_id}` | CB recommendations (`?n=`, max 50) |
| `GET` | `/api/recommend/hybrid/{user_id}` | LLM hybrid recommendations (`?n=`, max 50) |
| `POST` | `/api/recommend/cart` | Cart-aware recommendations |
| `GET` | `/api/recommend/also-bought/{product_id}` | Co-purchase recommendations |
| `POST` | `/api/chat` | AI chatbot |
| `POST` | `/api/chat/audio` | Voice chatbot (Whisper transcription) |
| `GET` | `/api/admin/generate-email` | Marketing email copy for a user (`?user_id=`) |
| `GET` | `/api/admin/stats` | Revenue, clicks, impressions by algorithm |
| `GET` | `/api/analytics/ctr` | CTR analytics |
| `GET` | `/api/analytics/ctr-timeline` | CTR trends over time (`?days=...`) |
| `GET` | `/api/analytics/ab-test` | A/B test results |
| `POST` | `/api/simulate/click` | Record a recommendation click |

## 🏗️ Architecture

- **Data Layer**: SQLite with synthetic e-commerce data (500 products, 200 users, ~5K reviews)
- **CF Engine**: Surprise SVD with GridSearchCV tuning (RMSE < 1.0)
- **CB Engine**: TF-IDF + Cosine Similarity on product text (weighted: category 3x, title 2x)
- **Semantic Engine**: Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS for query-to-product search
- **LLM Engine**: Groq (`llama-3.1-8b-instant`) first for speed, with NVIDIA NIM (`meta/llama-3.3-70b-instruct`) fallback for re-ranking + explanations
- **A/B Testing**: Chi-squared significance testing across 4 algorithm groups

## 🧪 Optional: Fine-Tune an E-commerce LLM

Generate a chat-style dataset from highly rated reviews, then fine-tune Llama 3.1 8B on Colab with Unsloth:

```bash
# Requires recommendation.db from setup_data.py / train_models.py
python generate_finetuning_data.py
# Writes finetune_dataset.jsonl
```

Open `finetune_colab.ipynb` in Google Colab (Runtime → T4 GPU), upload `finetune_dataset.jsonl`, and run the cells.

## 📄 License

MIT License