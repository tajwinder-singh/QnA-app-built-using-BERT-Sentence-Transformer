# QnA Semantic Search System using Sentence Transformers + Flask


https://github.com/user-attachments/assets/239d90f5-6f49-4082-b91c-9e747fdb7886


## Overview
This project builds a simple **semantic search QnA system** using a pre-trained
Sentence Transformer model. The system retrieves the **top 3 semantically closest
QnA pairs** from an e-commerce dataset by comparing embeddings.

---

## Step 1: Model & Embedding Preparation
- Loaded a **pre-trained Sentence Transformer** model.
- Encoded all dataset questions into fixed-size embeddings.
- Saved the embeddings (`.pt` file) for fast startup.
- Loaded the original dataset (`.csv`) alongside their embeddings.

---

## Step 2: Backend (Flask)

**File:** `app.py`

- Loads all components at initialization:
  - Sentence Transformer model  
  - Precomputed embeddings  
  - QnA dataset  
- On each user query:
  1. Convert query to embedding  
  2. Compute **cosine similarity** using `util.cos_sim`  
  3. Extract Top-3 matches  
  4. Display matched question–answer pairs  
- Fully server-side rendering using Jinja2 + Flask.

---

## Step 3: Frontend (HTML)

**File:** `index.html`

- Dark-theme interface with:
  - Search bar  
  - Submit button  
  - Neat result boxes for matched QnA entries  
- Results dynamically appear on the same page after each search.

---

## Step 4: Retrieval Logic

1. Receive user query (POST request)  
2. Encode query → generate query embedding  
3. Compute cosine similarity with stored document embeddings  
4. Identify highest-scoring QnA pairs  
5. Render them in HTML  

This structure ensures fast and meaningful semantic retrieval.

---

## Learnings
- **Semantic embeddings** are superior for QnA matching compared to keyword search.
- Precomputing embeddings drastically reduces inference time.
- Flask provides a clean and minimal structure for deploying small NLP projects.
- Sentence Transformers allow easy vector search without complex infrastructure.

---

## Tech Stack
- Python  
- Flask  
- Sentence Transformers  
- PyTorch  
- Pandas  
- HTML + CSS (Jinja2)

---

## Reflection
This project helped reinforce how **embedding-based retrieval works internally**.
Encoding queries into vectors and comparing them with precomputed document embeddings
provides an efficient and scalable approach for QnA systems.

---

## Question for Readers
Which similarity metric do you rely on for semantic search?
**Cosine similarity** or **Dot-product**?

---

#NLP #SemanticSearch #SentenceTransformers #MachineLearning #Flask #DeepLearning #Python #AI #VectorSearch #QnA
