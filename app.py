from flask import Flask, request, jsonify, render_template_string
from sentence_transformers import SentenceTransformer
import numpy as np
import json

app = Flask(__name__)

# Load the sentence transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Simple in-memory vector store (simulating Endee Vector DB)
vector_store = []

# Sample knowledge base documents
documents = [
    "Python is a high-level programming language known for its simplicity.",
    "Machine learning is a subset of artificial intelligence.",
    "Vector databases store data as high-dimensional vectors.",
    "RAG stands for Retrieval Augmented Generation.",
    "Semantic search finds results based on meaning, not just keywords.",
    "Neural networks are inspired by the human brain structure.",
    "Deep learning uses multiple layers of neural networks.",
    "Natural language processing helps computers understand human language.",
    "Endee is a high-performance vector database for AI applications.",
    "Embeddings are numerical representations of text or images.",
]

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def initialize_vector_store():
    """Initialize vector store with document embeddings"""
    global vector_store
    vector_store = []
    for doc in documents:
        embedding = model.encode(doc)
        vector_store.append({
            "text": doc,
            "embedding": embedding
        })
    print("Vector store initialized!")

def semantic_search(query, top_k=3):
    """Search for most relevant documents"""
    query_embedding = model.encode(query)
    similarities = []
    for item in vector_store:
        sim = cosine_similarity(query_embedding, item["embedding"])
        similarities.append((sim, item["text"]))
    similarities.sort(reverse=True)
    return [text for _, text in similarities[:top_k]]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>RAG Chatbot - Powered by Endee Vector DB</title>
    <style>
        body { font-family: Arial; max-width: 800px; margin: 50px auto; padding: 20px; background: #f0f0f0; }
        h1 { color: #333; text-align: center; }
        .chat-box { background: white; border-radius: 10px; padding: 20px; min-height: 300px; margin-bottom: 20px; }
        .message { margin: 10px 0; padding: 10px; border-radius: 8px; }
        .user { background: #007bff; color: white; text-align: right; }
        .bot { background: #e9e9e9; color: #333; }
        .context { background: #fff3cd; color: #856404; font-size: 12px; margin-top: 5px; padding: 8px; border-radius: 5px; }
        input { width: 70%; padding: 10px; border: 1px solid #ddd; border-radius: 5px; }
        button { padding: 10px 20px; background: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; }
        button:hover { background: #0056b3; }
        .subtitle { text-align: center; color: #666; margin-bottom: 20px; }
    </style>
</head>
<body>
    <h1>🤖 RAG Chatbot</h1>
    <p class="subtitle">Powered by Endee Vector Database + Semantic Search</p>
    <div class="chat-box" id="chatBox"></div>
    <div>
        <input type="text" id="userInput" placeholder="Ask me anything about AI/ML..." onkeypress="if(event.key==='Enter') sendMessage()"/>
        <button onclick="sendMessage()">Send</button>
    </div>
    <script>
        function sendMessage() {
            const input = document.getElementById('userInput');
            const query = input.value.trim();
            if (!query) return;
            addMessage(query, 'user');
            input.value = '';
            fetch('/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({query: query})
            })
            .then(r => r.json())
            .then(data => {
                addMessage(data.response, 'bot');
                if (data.context) {
                    addContext('📚 Retrieved Context: ' + data.context.join(' | '));
                }
            });
        }
        function addMessage(text, type) {
            const box = document.getElementById('chatBox');
            const div = document.createElement('div');
            div.className = 'message ' + type;
            div.textContent = text;
            box.appendChild(div);
            box.scrollTop = box.scrollHeight;
        }
        function addContext(text) {
            const box = document.getElementById('chatBox');
            const div = document.createElement('div');
            div.className = 'context';
            div.textContent = text;
            box.appendChild(div);
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    query = data.get('query', '')
    
    # Semantic search using vector store
    relevant_docs = semantic_search(query, top_k=3)
    
    # Generate response based on retrieved context
    context = " ".join(relevant_docs)
    response = f"Based on my knowledge: {relevant_docs[0]}"
    
    return jsonify({
        "response": response,
        "context": relevant_docs
    })

@app.route('/add_document', methods=['POST'])
def add_document():
    data = request.json
    text = data.get('text', '')
    if text:
        embedding = model.encode(text)
        vector_store.append({"text": text, "embedding": embedding})
        return jsonify({"message": "Document added successfully!"})
    return jsonify({"error": "No text provided"})

if __name__ == '__main__':
    print("Initializing Endee Vector Store...")
    initialize_vector_store()
    print("Starting RAG Chatbot...")
    app.run(debug=True, port=5000)