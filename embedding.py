from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModel
import torch
from qdrant_client import QdrantClient, models

app = Flask(__name__)

QDRANT_URL = "https://52506b78-6c2b-4f73-ae20-97541dbc1c05.us-east-1-0.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.V0jzLYOHJ_iTGpnk38i53pQS-tEmVuAWS5920T1nSAg"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
COLLECTION_NAME = "petcaring_embedding"

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

# Set up Qdrant client
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

def get_embedding(text):
    model.eval()
    encoded_input = tokenizer([text], padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
        embedding = mean_pooling(model_output, encoded_input['attention_mask'])
    return embedding[0].tolist()

@app.route('/embed', methods=['POST'])
def generate_embedding():
    data = request.json
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400
    
    try:
        text = data['text']
        embedding = get_embedding(text)
        return jsonify({"embedding": embedding})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/search_qdrant', methods=['POST'])
def search_qdrant():
    data = request.json
    if not data or 'query_vector' not in data:
        return jsonify({"error": "No query vector provided"}), 400
    
    try:
        query_vector = data['query_vector']
        limit = data.get('limit', 8)
        vector_name = data.get('vector_name', 'petcaring_vector')
        
        search_result = qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=(vector_name, query_vector),
            limit=limit
        )
        
        results = []
        for scored_point in search_result:
            result = {
                "id": scored_point.id,
                "score": scored_point.score,
                "payload": scored_point.payload
            }
            results.append(result)
        
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/hybrid_search_qdrant', methods=['POST'])
def hybrid_search_qdrant():
    data = request.json
    if not data or 'query_vector' not in data or 'keyword' not in data:
        return jsonify({"error": "Missing query_vector or keyword"}), 400

    try:
        query_vector = data['query_vector']
        keyword = data['keyword']
        limit = data.get('limit', 8)
        vector_name = data.get('vector_name', 'petcaring_vector')
        payload_field = 'text'
        
        print(f"Received keyword: {keyword}")

        search_result = qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=(vector_name, query_vector),
            limit=limit,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key = payload_field,
                        match=models.MatchText(text=keyword),
                    )
                ]
            ),
        )
        print(search_result)
        results = []
        for scored_point in search_result:
            result = {
                "id": scored_point.id,
                "score": scored_point.score,
                "payload": scored_point.payload
            }
            results.append(result)

        if not results:
            search_result_only_similarity = qdrant_client.search(
                collection_name=COLLECTION_NAME,
                query_vector=(vector_name, query_vector),
                limit=limit,
            )
            for scored_point in search_result_only_similarity:
                results.append({
                    "id": scored_point.id,
                    "score": scored_point.score,
                    "payload": scored_point.payload,
                })

        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
