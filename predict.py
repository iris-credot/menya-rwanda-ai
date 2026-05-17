import json
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

print("🤖 Loading Menya Rwanda AI Model...")

# Load saved model and tokenizer
model     = DistilBertForSequenceClassification.from_pretrained('./trained_model')
tokenizer = DistilBertTokenizer.from_pretrained('./trained_model')
model.eval()

# Load label mapping
with open('label_mapping.json', 'r') as f:
    label_mapping = json.load(f)

def predict(text):
    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=128,
    )

    # Get prediction
    with torch.no_grad():
        outputs = model(**inputs)
        logits  = outputs.logits

    # Get probabilities
    probs      = torch.softmax(logits, dim=1)[0]
    pred_id    = torch.argmax(probs).item()
    pred_label = label_mapping[str(pred_id)]
    confidence = probs[pred_id].item()

    # All category probabilities
    all_probs = {
        label_mapping[str(i)]: round(probs[i].item() * 100, 2)
        for i in range(len(label_mapping))
    }

    return {
        'text': text,
        'predicted_category': pred_label,
        'confidence': f"{confidence:.2%}",
        'all_probabilities': all_probs,
    }

# ─── Test predictions ─────────────────────────────────────────────────────────
test_queries = [
    "Tell me about King's Palace Museum in Nyanza",
    "What happened during the 1994 genocide?",
    "Are there gorillas in Volcanoes National Park?",
    "Who built the colonial buildings in Rwanda?",
    "What is the Intore traditional dance?",
    "I want to visit a memorial site",
    "Where can I see wildlife in Rwanda?",
]

print("\n" + "="*60)
print("🧪 TESTING YOUR TRAINED MODEL")
print("="*60)

for query in test_queries:
    result = predict(query)
    print(f"\n📝 Query: {result['text']}")
    print(f"🎯 Predicted: {result['predicted_category']}")
    print(f"📊 Confidence: {result['confidence']}")
    print(f"📈 All probabilities: {result['all_probabilities']}")
    print("-"*40)