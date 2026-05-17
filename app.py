from flask import Flask, request, jsonify
import torch
import json
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = Flask(__name__)

# Load model once at startup
print("Loading model...")
model     = DistilBertForSequenceClassification.from_pretrained('./trained_model')
tokenizer = DistilBertTokenizer.from_pretrained('./trained_model')
model.eval()

with open('label_mapping.json', 'r') as f:
    label_mapping = json.load(f)

print("Model ready!")

@app.route('/health', methods=['GET'])
def health():
    return jsonify({ 'status': 'ok', 'model': 'menya-rwanda-classifier' })

@app.route('/predict', methods=['POST'])
def predict():
    data        = request.json
    text        = data.get('text', '')
    description = data.get('description', '')
    location    = data.get('location', '')

    if not text:
        return jsonify({ 'error': 'text is required' }), 400

    combined = f"{text} {description} Location: {location}".strip()

    inputs = tokenizer(
        combined,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=256,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs   = torch.softmax(outputs.logits, dim=1)[0]
        pred_id = torch.argmax(probs).item()

    predicted = label_mapping[str(pred_id)]
    confidence = probs[pred_id].item()

    all_probs = {
        label_mapping[str(i)]: round(probs[i].item() * 100, 2)
        for i in range(len(label_mapping))
    }

    return jsonify({
        'predicted_category': predicted,
        'confidence': round(confidence * 100, 2),
        'all_probabilities': all_probs,
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
    #render.com → New → Web Service
#Connect your menya-rwanda-ai GitHub repo
#Fill in:
  #- Language: Python
 # - Build Command: pip install -r requirements.txt
 # - Start Command: python app.py
#Deploy