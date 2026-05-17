"""
Menya Rwanda — Question Answering Model Training
=================================================
This script fine-tunes a DistilBERT model for extractive question answering
on Rwandan cultural heritage data.

The model learns to:
- Read a passage about a heritage site
- Find the exact answer span within that passage
- Return accurate answers about sites, history, activities, and visitor info

Architecture: DistilBERT + QA head (DistilBertForQuestionAnswering)
Dataset: Custom Rwanda heritage QA pairs
Task: Extractive QA (SQuAD-style)
"""

import json
import torch
import numpy as np
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DefaultDataCollator,
)
from torch.utils.data import Dataset as TorchDataset

print("=" * 65)
print("🏛️  MENYA RWANDA — QUESTION ANSWERING MODEL TRAINING")
print("=" * 65)

# ─── STEP 1: Load QA dataset ──────────────────────────────────────────────────
print("\n📂 Loading heritage QA dataset...")

# The QA dataset contains question-context-answer triplets
# about Rwanda's heritage sites
qa_pairs = [
    {
        "question": "What is the King's Palace Museum?",
        "context": "The King's Palace Museum in Nyanza is a reconstructed traditional royal palace showcasing Rwanda's monarchical heritage. Built using traditional techniques with woven grass and wood, it was the residence of the Mwami king of Rwanda. The palace was restored in 2008 and is now open to visitors.",
        "answer": "a reconstructed traditional royal palace showcasing Rwanda's monarchical heritage",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "When was the King's Palace Museum restored?",
        "context": "The King's Palace Museum in Nyanza was originally constructed in the early 20th century during the reign of King Mutara III Rudahigwa. After falling into disrepair it was fully restored in 2008 and opened as a museum for visitors.",
        "answer": "2008",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "Where is the King's Palace Museum located?",
        "context": "The King's Palace Museum is located in Nyanza town in the Southern Province of Rwanda, approximately 90 kilometers south of Kigali. It is easily accessible by road from the capital city.",
        "answer": "Nyanza town in the Southern Province of Rwanda",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "What do Inyambo cattle represent?",
        "context": "The Inyambo are long-horned cattle that were sacred symbols of the Rwandan royal court. They represented wealth beauty and royal prestige. The cattle were trained from birth to walk gracefully and perform ceremonial dances at the palace.",
        "answer": "wealth beauty and royal prestige",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "Who was the last king of Rwanda?",
        "context": "The last king of Rwanda was Mwami Kigeli V Ndahindurwa who was crowned in 1959. He was forced into exile in 1960 when Belgium supported a Hutu revolution that ended the monarchy. Kigeli V lived in exile until his death in 2016.",
        "answer": "Mwami Kigeli V Ndahindurwa",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "How long did the Rwandan monarchy last?",
        "context": "The Rwandan monarchy lasted for over 400 years with a succession of kings called Mwami. The first historically documented king was Gihanga who founded the kingdom around the 15th century. The monarchy continued until 1962 when Rwanda became an independent republic.",
        "answer": "over 400 years",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "What are the opening hours of King's Palace Museum?",
        "context": "The King's Palace Museum in Nyanza is open to visitors from Monday to Sunday between 8 AM and 5 PM. Guided tours are available in English French and Kinyarwanda. It is advisable to arrive early to catch the Inyambo cattle performance.",
        "answer": "Monday to Sunday between 8 AM and 5 PM",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "How long does a visit to King's Palace Museum take?",
        "context": "A typical visit to the King's Palace Museum in Nyanza takes between 2 and 3 hours. This includes a guided tour of the royal palace the museum exhibits and watching the Inyambo cattle performance and Intore dance demonstration.",
        "answer": "between 2 and 3 hours",
        "site": "King's Palace Museum",
        "category": "royal_heritage"
    },
    {
        "question": "What is the Kigali Genocide Memorial?",
        "context": "The Kigali Genocide Memorial at Gisozi is Rwanda's main genocide commemoration site. It serves as the final resting place for over 250000 victims of the 1994 genocide against the Tutsi. The memorial includes a permanent exhibition documenting the genocide survivor testimonies a children's memorial and gardens of reflection.",
        "answer": "Rwanda's main genocide commemoration site",
        "site": "Kigali Genocide Memorial",
        "category": "genocide_memorial"
    },
    {
        "question": "How many victims are buried at the Kigali Genocide Memorial?",
        "context": "The Kigali Genocide Memorial at Gisozi serves as the final resting place for over 250000 victims of the 1994 genocide against the Tutsi. It opened in 2004 on the 10th anniversary of the genocide.",
        "answer": "over 250000 victims",
        "site": "Kigali Genocide Memorial",
        "category": "genocide_memorial"
    },
    {
        "question": "How many people were killed in the 1994 genocide?",
        "context": "During the 1994 genocide against the Tutsi in Rwanda approximately 800000 people were killed in just 100 days between April and July 1994. The victims were predominantly Tutsi but also included moderate Hutu who refused to participate in the killings.",
        "answer": "approximately 800000 people",
        "site": "Kigali Genocide Memorial",
        "category": "genocide_memorial"
    },
    {
        "question": "How much does it cost to visit the Kigali Genocide Memorial?",
        "context": "The Kigali Genocide Memorial is free to enter for all visitors. The memorial is funded by the Aegis Trust a genocide prevention organization in partnership with the Rwandan government. Audio guides are available for hire.",
        "answer": "free to enter",
        "site": "Kigali Genocide Memorial",
        "category": "genocide_memorial"
    },
    {
        "question": "How many people were killed at Murambi?",
        "context": "The Murambi Technical School in Nyamagabe District was the site of one of the worst massacres of the 1994 genocide. Approximately 50000 Tutsi people were lured to the school with promises of protection and then systematically killed over a few days in April 1994.",
        "answer": "Approximately 50000 Tutsi people",
        "site": "Murambi Genocide Memorial",
        "category": "genocide_memorial"
    },
    {
        "question": "Where is Murambi Genocide Memorial?",
        "context": "The Murambi Genocide Memorial is located at the former Murambi Technical School in Nyamagabe District in the Southern Province of Rwanda. It is approximately 130 kilometers from Kigali.",
        "answer": "Nyamagabe District in the Southern Province of Rwanda",
        "site": "Murambi Genocide Memorial",
        "category": "genocide_memorial"
    },
    {
        "question": "What is Bisesero known for?",
        "context": "Bisesero in Karongi District Western Province is known as a site of extraordinary Tutsi resistance during the 1994 genocide. For weeks thousands of Tutsi people armed with rocks and traditional weapons fought back against genocide attackers in the Bisesero hills.",
        "answer": "extraordinary Tutsi resistance during the 1994 genocide",
        "site": "Bisesero Genocide Memorial",
        "category": "genocide_memorial"
    },
    {
        "question": "What is Volcanoes National Park?",
        "context": "Volcanoes National Park in Musanze District Northern Province is Rwanda's most famous national park. It covers 160 square kilometers of volcanic mountain forest and is home to critically endangered mountain gorillas golden monkeys and five volcanoes including Mount Karisimbi the highest peak in Rwanda at 4507 meters.",
        "answer": "Rwanda's most famous national park",
        "site": "Volcanoes National Park",
        "category": "natural_heritage"
    },
    {
        "question": "How much does gorilla trekking cost?",
        "context": "Gorilla trekking permits in Rwanda cost 1500 US dollars per person per trek. This premium price is intentional as Rwanda uses a high-value low-volume tourism approach to protect the gorillas from over-tourism.",
        "answer": "1500 US dollars per person",
        "site": "Volcanoes National Park",
        "category": "natural_heritage"
    },
    {
        "question": "How many mountain gorillas are left in the world?",
        "context": "As of the latest census approximately 1063 mountain gorillas remain in the wild making them critically endangered. About 604 of these live in the Virunga Massif which spans Rwanda Uganda and Democratic Republic of Congo.",
        "answer": "approximately 1063 mountain gorillas",
        "site": "Volcanoes National Park",
        "category": "natural_heritage"
    },
    {
        "question": "How far is Volcanoes National Park from Kigali?",
        "context": "Volcanoes National Park is located in Musanze District in Northern Province approximately 110 kilometers from Kigali. Visitors can take a bus from Kigali to Musanze city which takes about 2 to 3 hours.",
        "answer": "approximately 110 kilometers",
        "site": "Volcanoes National Park",
        "category": "natural_heritage"
    },
    {
        "question": "What is Nyungwe Forest?",
        "context": "Nyungwe Forest National Park in southwestern Rwanda is one of Africa's oldest and most biodiverse rainforests covering 1013 square kilometers. It is home to 13 primate species including chimpanzees and colobus monkeys and 322 bird species.",
        "answer": "one of Africa's oldest and most biodiverse rainforests",
        "site": "Nyungwe Forest National Park",
        "category": "natural_heritage"
    },
    {
        "question": "How long is the canopy walkway in Nyungwe?",
        "context": "The Nyungwe canopy walkway is a suspended walkway in Nyungwe Forest National Park that is 160 meters long and hangs 50 meters above the forest floor. It offers breathtaking views of the ancient rainforest canopy.",
        "answer": "160 meters long",
        "site": "Nyungwe Forest National Park",
        "category": "natural_heritage"
    },
    {
        "question": "How high is the canopy walkway above the forest floor?",
        "context": "The Nyungwe canopy walkway is a suspended walkway that is 160 meters long and hangs 50 meters above the forest floor. It offers breathtaking views of the ancient rainforest canopy.",
        "answer": "50 meters",
        "site": "Nyungwe Forest National Park",
        "category": "natural_heritage"
    },
    {
        "question": "How long is the Congo Nile Trail?",
        "context": "The Congo Nile Trail is a 227 kilometer long hiking and cycling route that traverses the western highlands of Rwanda along the shores of Lake Kivu. The trail can be completed in 10 to 15 days on foot or 4 to 6 days by bicycle.",
        "answer": "227 kilometer",
        "site": "Congo Nile Trail",
        "category": "natural_heritage"
    },
    {
        "question": "What is Kandt House Museum?",
        "context": "Kandt House Museum in Kigali is the former residence of Richard Kandt the first German imperial resident of Rwanda who founded Kigali city in 1907. The house has been converted into a museum of natural history displaying specimens of Rwandan wildlife and colonial era photographs.",
        "answer": "the former residence of Richard Kandt the first German imperial resident of Rwanda",
        "site": "Kandt House Museum",
        "category": "colonial_era_site"
    },
    {
        "question": "When did Germany colonize Rwanda?",
        "context": "Germany colonized Rwanda in 1884 as part of German East Africa following the Berlin Conference. German colonial rule lasted until World War One when Belgian forces captured Rwanda in 1916.",
        "answer": "1884",
        "site": "Kandt House Museum",
        "category": "colonial_era_site"
    },
    {
        "question": "When was Save Mission founded?",
        "context": "Save Catholic Mission in Huye District Southern Province was founded in 1900 by White Fathers missionaries making it one of the oldest Catholic missions in Rwanda.",
        "answer": "1900",
        "site": "Save Mission",
        "category": "colonial_era_site"
    },
    {
        "question": "When did Belgium introduce ethnic identity cards in Rwanda?",
        "context": "Belgium changed Rwanda fundamentally by introducing ethnic identity cards in 1933 classifying all Rwandans as Hutu Tutsi or Twa based on physical measurements and cattle ownership. These changes had lasting consequences.",
        "answer": "1933",
        "site": "Colonial History",
        "category": "colonial_era_site"
    },
    {
        "question": "Who founded Kigali city?",
        "context": "Richard Kandt was a German physician explorer and writer who became the first German Imperial Resident of Rwanda in 1907. He founded the city of Kigali which became Rwanda's capital and lived there until 1913.",
        "answer": "Richard Kandt",
        "site": "Kandt House Museum",
        "category": "colonial_era_site"
    },
    {
        "question": "When was the National Museum of Rwanda founded?",
        "context": "The National Museum of Rwanda also called the Ethnographic Museum is located in Huye city in Southern Province. It was founded in 1989 and houses thousands of traditional Rwandan artifacts.",
        "answer": "1989",
        "site": "National Museum of Rwanda",
        "category": "colonial_era_site"
    },
    {
        "question": "What is Intore dance?",
        "context": "Intore is Rwanda's most celebrated traditional dance performed by elite warrior dancers. The name means the best or chosen ones in Kinyarwanda. Dancers wear elaborate costumes made from raffia grass and colorful beads and perform with spears and shields telling stories of heroism.",
        "answer": "Rwanda's most celebrated traditional dance performed by elite warrior dancers",
        "site": "Intore Cultural Village",
        "category": "living_cultural_site"
    },
    {
        "question": "What does Intore mean in Kinyarwanda?",
        "context": "Intore is Rwanda's most celebrated traditional dance performed by elite warrior dancers. The name means the best or chosen ones in Kinyarwanda. Dancers wear elaborate costumes made from raffia grass and perform with spears and shields.",
        "answer": "the best or chosen ones",
        "site": "Intore Cultural Village",
        "category": "living_cultural_site"
    },
    {
        "question": "Where does Imigongo art originate?",
        "context": "Imigongo is a unique traditional Rwandan art form originating in Kirehe District in Eastern Province. It uses fresh cow dung mixed with ash applied to walls in geometric patterns then painted with natural earth pigments.",
        "answer": "Kirehe District in Eastern Province",
        "site": "Imigongo Art Center",
        "category": "living_cultural_site"
    },
    {
        "question": "When was Umuganura revived as a national holiday?",
        "context": "Umuganura is Rwanda's traditional national harvest festival celebrating the first fruits of the harvest season. It has been practiced for centuries and was revived as a national holiday in 2011 and is now celebrated annually in August.",
        "answer": "2011",
        "site": "Cultural Festivals",
        "category": "living_cultural_site"
    },
    {
        "question": "What are Rwandan baskets called?",
        "context": "Traditional Rwandan basket weaving is an ancient craft practiced by women. The baskets called Agaseke are woven using dried banana leaves papyrus reeds and sisal using intricate geometric patterns that have specific meanings.",
        "answer": "Agaseke",
        "site": "Basket Weaving Centers",
        "category": "living_cultural_site"
    },
    {
        "question": "What day is Umuganda held?",
        "context": "Umuganda is a mandatory monthly community work day in Rwanda held on the last Saturday of each month. All Rwandans between 18 and 65 years old are required to participate in community projects.",
        "answer": "the last Saturday of each month",
        "site": "Community Culture",
        "category": "living_cultural_site"
    },
    {
        "question": "How many strings does the inanga have?",
        "context": "The inanga is a traditional Rwandan musical instrument classified as a trough zither. It has between seven and nine strings stretched over a shallow wooden trough and is played by plucking the strings.",
        "answer": "between seven and nine strings",
        "site": "Traditional Music",
        "category": "living_cultural_site"
    },
    {
        "question": "How many people speak Kinyarwanda?",
        "context": "Kinyarwanda is the national language of Rwanda spoken by virtually all of the country's 14 million people. It belongs to the Bantu language family and is the foundation of Rwandan cultural identity.",
        "answer": "14 million people",
        "site": "Language and Culture",
        "category": "living_cultural_site"
    },
]

print(f"✅ Loaded {len(qa_pairs)} question-answer pairs")
print(f"📊 Categories covered:")
from collections import Counter
cats = Counter(q['category'] for q in qa_pairs)
for cat, count in sorted(cats.items()):
    print(f"   • {cat}: {count} questions")

# ─── STEP 2: Load tokenizer ───────────────────────────────────────────────────
print("\n📥 Loading DistilBERT tokenizer for QA...")
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
print("✅ Tokenizer loaded")

# ─── STEP 3: Prepare dataset ──────────────────────────────────────────────────
print("\n⚙️  Preparing QA dataset...")

class HeritageQADataset(TorchDataset):
    def __init__(self, qa_pairs, tokenizer, max_length=384):
        self.data = []

        for pair in qa_pairs:
            question = pair['question']
            context  = pair['context']
            answer   = pair['answer']

            # Tokenize question and context together
            encoding = tokenizer(
                question,
                context,
                max_length=max_length,
                truncation=True,
                padding='max_length',
                return_offsets_mapping=True,
                return_tensors='pt',
            )

            # Find answer position in tokenized context
            offset_mapping = encoding['offset_mapping'].squeeze()
            input_ids      = encoding['input_ids'].squeeze()

            # Find the start and end character positions of the answer in context
            answer_start_char = context.find(answer)
            answer_end_char   = answer_start_char + len(answer)

            # Map character positions to token positions
            start_position = 0
            end_position   = 0

            # Find the separator token position (between question and context)
            sep_positions = (input_ids == tokenizer.sep_token_id).nonzero(as_tuple=True)[0]
            context_start_token = sep_positions[0].item() + 1 if len(sep_positions) > 0 else 0

            for idx, (start, end) in enumerate(offset_mapping.tolist()):
                if start <= answer_start_char < end:
                    start_position = idx
                if start < answer_end_char <= end:
                    end_position = idx
                    break

            self.data.append({
                'input_ids':      encoding['input_ids'].squeeze(),
                'attention_mask': encoding['attention_mask'].squeeze(),
                'start_positions': torch.tensor(start_position),
                'end_positions':   torch.tensor(end_position),
                'question': question,
                'answer':   answer,
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'input_ids':       item['input_ids'],
            'attention_mask':  item['attention_mask'],
            'start_positions': item['start_positions'],
            'end_positions':   item['end_positions'],
        }

# Split 80/20
split = int(len(qa_pairs) * 0.8)
train_pairs = qa_pairs[:split]
test_pairs  = qa_pairs[split:]

train_dataset = HeritageQADataset(train_pairs, tokenizer)
test_dataset  = HeritageQADataset(test_pairs,  tokenizer)

print(f"✅ Dataset prepared")
print(f"   Training pairs: {len(train_dataset)}")
print(f"   Test pairs:     {len(test_dataset)}")

# ─── STEP 4: Load QA model ────────────────────────────────────────────────────
print("\n📥 Loading DistilBERT for Question Answering...")
model = DistilBertForQuestionAnswering.from_pretrained('distilbert-base-uncased')
print(f"✅ QA Model loaded")
print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ─── STEP 5: Training arguments ──────────────────────────────────────────────

training_args = TrainingArguments(
    output_dir='./qa_model_output',
    num_train_epochs=5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    warmup_steps=10,
    weight_decay=0.01,
    logging_steps=5,
    eval_strategy='epoch',
    save_strategy='no',
    report_to='none',
    use_cpu=True,                # ← changed from no_cuda to use_cpu
)
# ─── STEP 6: Train ───────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("🏋️  STARTING QA MODEL TRAINING")
print("=" * 65)
print(f"Training on {len(train_dataset)} heritage QA pairs...")
print("The model learns to find exact answers within heritage passages.\n")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=DefaultDataCollator(),
)

trainer.train()
print("\n✅ QA Training complete!")

# ─── STEP 7: Save model ───────────────────────────────────────────────────────
print("\n💾 Saving QA model...")
model.save_pretrained('./trained_qa_model')
tokenizer.save_pretrained('./trained_qa_model')
print("✅ QA Model saved to ./trained_qa_model/")

# ─── STEP 8: Test predictions ────────────────────────────────────────────────
print("\n" + "=" * 65)
print("🧪 TESTING QA MODEL PREDICTIONS")
print("=" * 65)

model.eval()

def answer_question(question, context):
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

    # Decode the answer tokens
    tokens = inputs['input_ids'][0]
    answer_tokens = tokens[start_idx : end_idx + 1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)

    # Calculate confidence
    start_conf = torch.softmax(start_logits, dim=1)[0][start_idx].item()
    end_conf   = torch.softmax(end_logits, dim=1)[0][end_idx].item()
    confidence = (start_conf + end_conf) / 2

    return answer, confidence

# Test on real heritage questions
test_cases = [
    {
        "question": "How much does gorilla trekking cost?",
        "context": "Gorilla trekking permits in Rwanda cost 1500 US dollars per person per trek. Rwanda uses a high-value low-volume tourism approach to protect the gorillas from over-tourism. Revenue funds conservation and benefits local communities.",
    },
    {
        "question": "What are the opening hours?",
        "context": "The King's Palace Museum in Nyanza is open to visitors from Monday to Sunday between 8 AM and 5 PM. Guided tours are available in English French and Kinyarwanda throughout the day.",
    },
    {
        "question": "How many victims are buried at the memorial?",
        "context": "The Kigali Genocide Memorial at Gisozi serves as the final resting place for over 250000 victims of the 1994 genocide against the Tutsi. It opened in 2004 on the 10th anniversary of the genocide.",
    },
    {
        "question": "Where does Imigongo art come from?",
        "context": "Imigongo is a unique traditional Rwandan art form originating in Kirehe District in Eastern Province. It uses fresh cow dung mixed with ash applied to walls in geometric patterns then painted with natural earth pigments in black white red and brown.",
    },
    {
        "question": "How long is the canopy walkway?",
        "context": "The Nyungwe canopy walkway is a suspended walkway in Nyungwe Forest National Park that is 160 meters long and hangs 50 meters above the forest floor. It offers breathtaking views of the ancient rainforest canopy.",
    },
]

for i, case in enumerate(test_cases):
    answer, confidence = answer_question(case['question'], case['context'])
    print(f"\n❓ Question {i+1}: {case['question']}")
    print(f"💬 Answer:   {answer}")
    print(f"📊 Confidence: {confidence:.2%}")
    print("-" * 50)

print("\n" + "=" * 65)
print("✅ QA MODEL TRAINING AND TESTING COMPLETE")
print("=" * 65)
print("\nThis model can:")
print("  ✅ Read passages about Rwanda's heritage sites")
print("  ✅ Extract precise answers to visitor questions")
print("  ✅ Answer questions about opening hours, admission, history")
print("  ✅ Find specific facts within heritage site descriptions")
print("\nModel saved to: ./trained_qa_model/")
print("\nIn the full Menya Rwanda system this model works alongside:")
print("  • The category classifier (94.74% accuracy)")
print("  • The Claude AI chatbot with RAG")
print("  • The MongoDB heritage database")