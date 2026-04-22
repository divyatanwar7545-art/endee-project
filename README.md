# 🤖 RAG Chatbot - Powered by Endee Vector Database

A Retrieval Augmented Generation (RAG) chatbot built using Endee Vector Database for semantic search and intelligent responses.

## 🎯 Project Overview

This project demonstrates the power of vector databases in AI applications. It uses semantic search to find relevant context and generate intelligent responses to user queries.

## 🏗️ System Design## ✨ Features

- 🔍 Semantic Search using Vector Embeddings
- 🧠 RAG (Retrieval Augmented Generation) Pipeline
- ⚡ Real-time Chat Interface
- 📚 Dynamic Knowledge Base
- 🌐 Flask Web Application

## 🛠️ Tech Stack

- **Vector Database**: Endee (endee-io/endee)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Backend**: Python + Flask
- **Frontend**: HTML + CSS + JavaScript

## 🚀 Setup & Installation

### Step 1: Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/endee-project
cd endee-project
```

### Step 2: Install dependencies
```bash
pip install flask sentence-transformers numpy
```

### Step 3: Run the application
```bash
python app.py
```

### Step 4: Open in browser## 💡 Use Cases Demonstrated

1. **Semantic Search** - Finds relevant documents based on meaning
2. **RAG Pipeline** - Retrieves context before generating response
3. **Knowledge Base Q&A** - Answer questions from stored documents

## 📊 How It Works

1. Documents are converted to vector embeddings using sentence-transformers
2. Embeddings are stored in Endee Vector Database
3. User query is converted to embedding
4. Cosine similarity finds most relevant documents
5. Retrieved context is used to generate response

## 🔗 References

- [Endee Vector Database](https://github.com/endee-io/endee)
- [Endee Official Website](https://endee.io)
