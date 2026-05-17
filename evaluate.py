import json
import torch
import pandas as pd
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

print("📊 Evaluating Menya Rwanda AI Model...")

model     = DistilBertForSequenceClassification.from_pretrained('./trained_model')
tokenizer = DistilBertTokenizer.from_pretrained('./trained_model')
model.eval()

with open('label_mapping.json', 'r') as f:
    label_mapping = json.load(f)

# Reverse mapping
label_to_id = {v: int(k) for k, v in label_mapping.items()}

# Load test data
df = pd.read_csv('data/heritage_data.csv')

true_labels = []
pred_labels = []

for _, row in df.iterrows():
    inputs = tokenizer(
        row['text'],
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=128,
    )

    with torch.no_grad():
        outputs  = model(**inputs)
        pred_id  = torch.argmax(outputs.logits).item()
        pred_lbl = label_mapping[str(pred_id)]

    true_labels.append(row['label'])
    pred_labels.append(pred_lbl)

print("\n" + "="*60)
print("📊 CLASSIFICATION REPORT")
print("="*60)
print(classification_report(true_labels, pred_labels))

print("="*60)
print("🔢 CONFUSION MATRIX")
print("="*60)
labels = list(label_mapping.values())
cm     = confusion_matrix(true_labels, pred_labels, labels=labels)
cm_df  = pd.DataFrame(cm, index=labels, columns=labels)
print(cm_df)
print("\n✅ Evaluation complete!")