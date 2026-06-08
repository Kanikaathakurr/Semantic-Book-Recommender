---
title: Semantic Book Recommender
emoji: 🔥
colorFrom: red
colorTo: red
sdk: gradio
sdk_version: "6.17.3"
python_version: "3.13"
app_file: app.py
pinned: false
license: mit
---
# 📚 Semantic Book Recommender

An AI-powered book recommendation system that combines **semantic search**, **LLM-based text classification**, and **emotion analysis** to deliver personalized book recommendations based on a user's natural language description.

Unlike traditional recommenders that rely on keywords or predefined tags, this system understands the **meaning** of user queries using vector embeddings and retrieves books based on semantic similarity.

---

## 🚀 Features

### 🔍 Semantic Search

* Converts book descriptions and user queries into dense vector embeddings.
* Retrieves books based on semantic meaning rather than exact keyword matches.
* Supports natural language queries such as:

  * *"A story about forgiveness and redemption"*
  * *"A suspenseful mystery involving crime"*
  * *"An inspiring book about personal growth"*

### 🏷️ Automated Genre Classification

* Uses a Transformer-based Zero-Shot Classification model to simplify noisy book categories into:

  * Fiction
  * Nonfiction
  * Children's Fiction
  * Children's Nonfiction

### 😊 Emotion-Aware Recommendations

* Extracts emotional tone from book descriptions using a fine-tuned Transformer model.
* Supports filtering recommendations by:

  * Happy
  * Surprising
  * Angry
  * Suspenseful
  * Sad

### 🌐 Interactive Dashboard

* User-friendly Gradio interface.
* Real-time recommendation generation.
* Category and emotion-based filtering.
* Visual gallery of recommended books with cover images and descriptions.

---

## 🏗️ System Architecture

User Query
↓
Sentence Transformer Embedding
↓
Chroma Vector Database
↓
Semantic Similarity Search
↓
Category Filter
↓
Emotion Filter
↓
Gradio Dashboard

---

## 🛠️ Tech Stack

### Programming Language

* Python 3

### Data Processing

* Pandas
* NumPy

### NLP & LLMs

* Hugging Face Transformers
* Sentence Transformers
* LangChain

### Embedding Model

* `sentence-transformers/all-MiniLM-L6-v2`

Used to convert book descriptions and user queries into high-dimensional semantic vectors.

### Zero-Shot Classification Model

* `facebook/bart-large-mnli`

Used to classify books into simplified genre categories without additional task-specific training.

### Emotion Classification Model

* `j-hartmann/emotion-english-distilroberta-base`

Fine-tuned DistilRoBERTa model used to extract emotional signals from book descriptions.

Supported emotions:

* Joy
* Sadness
* Fear
* Anger
* Disgust
* Surprise
* Neutral

### Vector Database

* ChromaDB

Used to store and retrieve embedding vectors efficiently for semantic similarity search.

### LLM Framework

* LangChain

Used for:

* Document loading
* Text chunking
* Embedding generation
* Vector store integration

### Frontend / UI

* Gradio

Used to build an interactive web dashboard for querying and visualizing recommendations.

---

## 🧠 Machine Learning Pipeline

### 1. Data Preparation

* Cleaned and processed raw book metadata.
* Extracted book descriptions and category information.

### 2. Genre Simplification

* Mapped noisy categories to simplified labels.
* Used BART Large MNLI for missing category prediction.

### 3. Emotion Extraction

* Split descriptions into sentences.
* Generated emotion scores for each sentence.
* Stored maximum emotion probabilities per book.

### 4. Semantic Indexing

* Embedded all book descriptions using MiniLM.
* Stored vectors in ChromaDB.

### 5. Recommendation Generation

* Convert user query to embedding.
* Retrieve semantically similar books.
* Apply category filter.
* Apply emotion filter.
* Display ranked recommendations.

---

## 📈 Skills Demonstrated

* Natural Language Processing (NLP)
* Retrieval-Augmented Search
* Semantic Search Systems
* Vector Databases
* Transformer Models
* Hugging Face Ecosystem
* LangChain
* Feature Engineering
* Text Classification
* Sentiment & Emotion Analysis
* Interactive AI Application Development
* End-to-End ML Product Development

---

## Example Query

Input:

"A heartwarming story about friendship and overcoming adversity"

Output:

* Semantically relevant books
* Fiction category filtering
* Emotionally aligned recommendations emphasizing joy and inspiration

---

## Future Improvements

* Hybrid recommendation system combining semantic search with collaborative filtering.
* User authentication and reading history.
* Personalized recommendation ranking.
* Cloud deployment and scalable vector storage.
* RAG-based conversational book recommendation assistant.

---

## Author

Kanika Thakur

Built as an end-to-end NLP application demonstrating semantic retrieval, Transformer-based classification, vector databases, and interactive AI product development.

---
title: Semantic Book Recommender
emoji: 🔥
colorFrom: red
colorTo: red
sdk: gradio
sdk_version: 6.17.3
python_version: '3.13'
app_file: app.py
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
## 🌐 Live Demo

Try the deployed application on Hugging Face Spaces:

👉 **https://huggingface.co/spaces/kanikadumach/semantic-book-recommender**

