"""
Menya Rwanda — QA Model Prediction
====================================
Uses the trained QA model to answer questions about
Rwanda's heritage sites given a context passage.
"""

import torch
from transformers import DistilBertTokenizerFast, DistilBertForQuestionAnswering

print("=" * 65)
print("🤖 MENYA RWANDA — QA MODEL PREDICTION")
print("=" * 65)

# ─── Load model ───────────────────────────────────────────────────────────────
print("\n📥 Loading trained QA model...")
try:
    model     = DistilBertForQuestionAnswering.from_pretrained('./trained_qa_model')
    tokenizer = DistilBertTokenizerFast.from_pretrained('./trained_qa_model')
    model.eval()
    print("✅ QA Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Please run train_qa.py first to train the model")
    exit(1)

# ─── Answer function ──────────────────────────────────────────────────────────
def answer_question(question, context, top_k=1):
    inputs = tokenizer(
        question,
        context,
        return_tensors='pt',
        truncation=True,
        max_length=384,
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    start_logits = outputs.start_logits
    end_logits   = outputs.end_logits

    start_idx = torch.argmax(start_logits)
    end_idx   = torch.argmax(end_logits)

    # Make sure end comes after start
    if end_idx < start_idx:
        end_idx = start_idx

    tokens = inputs['input_ids'][0]
    answer_tokens = tokens[start_idx : end_idx + 1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)

    start_conf = torch.softmax(start_logits, dim=1)[0][start_idx].item()
    end_conf   = torch.softmax(end_logits, dim=1)[0][end_idx].item()
    confidence = (start_conf + end_conf) / 2

    return {
        'answer': answer.strip(),
        'confidence': round(confidence * 100, 2),
        'start_token': start_idx.item(),
        'end_token': end_idx.item(),
    }

# ─── Heritage site contexts ───────────────────────────────────────────────────
# In the real system these contexts come from the MongoDB database via RAG
SITE_CONTEXTS = {
    "kings_palace": """
        The King's Palace Museum in Nyanza is a reconstructed traditional royal palace
        showcasing Rwanda's monarchical heritage. Built using traditional techniques with
        woven grass and wood, it was the residence of the Mwami king of Rwanda. The palace
        was restored in 2008 and is now open to visitors. It is open Monday to Sunday
        between 8 AM and 5 PM. The admission fee is 3000 Rwandan Francs for adults and
        1500 for children. Guided tours are available in English French and Kinyarwanda.
        The Inyambo long-horned cattle perform ceremonial dances every morning. The museum
        is located in Nyanza town approximately 90 kilometers south of Kigali.
    """,
    "kigali_memorial": """
        The Kigali Genocide Memorial at Gisozi is Rwanda's main genocide commemoration site.
        It serves as the final resting place for over 250000 victims of the 1994 genocide
        against the Tutsi. The memorial includes a permanent exhibition documenting the
        genocide survivor testimonies a children's memorial and gardens of reflection.
        It opened in 2004 on the 10th anniversary of the genocide. Entry is free for all
        visitors. The memorial is open Monday to Sunday from 8 AM to 5 PM. Audio guides
        are available for hire. The memorial is located in Gasabo District Kigali City.
    """,
    "volcanoes_park": """
        Volcanoes National Park in Musanze District Northern Province is Rwanda's most
        famous national park. It covers 160 square kilometers of volcanic mountain forest
        and is home to critically endangered mountain gorillas golden monkeys and five
        volcanoes. Gorilla trekking permits cost 1500 US dollars per person. Golden monkey
        tracking costs 100 US dollars. The park is open year round. Park headquarters are
        at Kinigi approximately 15 kilometers from Musanze city which is 110 kilometers
        from Kigali. Mountain gorillas can only be visited with a licensed guide.
    """,
    "nyungwe_forest": """
        Nyungwe Forest National Park in southwestern Rwanda is one of Africa's oldest
        rainforests covering 1013 square kilometers. It is home to 13 primate species
        including chimpanzees and colobus monkeys and 322 bird species. The canopy walkway
        is 160 meters long and hangs 50 meters above the forest floor. Chimpanzee tracking
        costs 90 US dollars per person. The park has accommodation ranging from luxury
        lodges to budget guesthouses. Guided tours are available in English and French.
    """,
}

# ─── Run demonstrations ───────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("🧪 HERITAGE SITE QA DEMONSTRATIONS")
print("=" * 65)

demonstrations = [
    {
        "site": "King's Palace Museum",
        "context_key": "kings_palace",
        "questions": [
            "What are the opening hours?",
            "How much is the admission fee?",
            "Where is the museum located?",
            "What can visitors see at the palace?",
        ]
    },
    {
        "site": "Kigali Genocide Memorial",
        "context_key": "kigali_memorial",
        "questions": [
            "How many victims are buried at the memorial?",
            "How much does it cost to visit?",
            "When did the memorial open?",
        ]
    },
    {
        "site": "Volcanoes National Park",
        "context_key": "volcanoes_park",
        "questions": [
            "How much does gorilla trekking cost?",
            "How far is the park from Kigali?",
            "What animals live in the park?",
        ]
    },
    {
        "site": "Nyungwe Forest",
        "context_key": "nyungwe_forest",
        "questions": [
            "How long is the canopy walkway?",
            "How much does chimpanzee tracking cost?",
            "How many bird species are in Nyungwe?",
        ]
    },
]

for demo in demonstrations:
    print(f"\n🏛️  {demo['site'].upper()}")
    print("-" * 50)
    context = SITE_CONTEXTS[demo['context_key']]

    for question in demo['questions']:
        result = answer_question(question, context)
        conf_bar = '█' * int(result['confidence'] / 10)
        print(f"  ❓ {question}")
        print(f"  💬 {result['answer']}")
        print(f"  📊 {result['confidence']}% {conf_bar}")
        print()

# ─── Interactive mode ─────────────────────────────────────────────────────────
print("=" * 65)
print("💬 INTERACTIVE MODE")
print("Ask any question about Rwanda's heritage sites.")
print("Type 'quit' to exit.")
print("=" * 65)

print("\nAvailable site contexts:")
for key in SITE_CONTEXTS:
    print(f"  • {key}")

while True:
    print()
    site_key = input("📍 Enter site context key (or 'quit'): ").strip()

    if not site_key:
        print("Please enter one of the site keys listed above.")
        continue

    if site_key.lower() in ['quit', 'exit', 'q']:
        print("👋 Goodbye!")
        break

    if site_key not in SITE_CONTEXTS:
        print(f"❌ Unknown site. Choose from: {list(SITE_CONTEXTS.keys())}")
        continue

    question = input("❓ Enter your question: ").strip()

    if not question:
        print("Please enter a question.")
        continue

    context = SITE_CONTEXTS[site_key]
    result  = answer_question(question, context)

    print(f"\n💬 Answer:     {result['answer']}")
    print(f"📊 Confidence: {result['confidence']}%")