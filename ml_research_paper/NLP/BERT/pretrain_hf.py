from transformers import BertTokenizer, BertForPreTraining

# Load pre-trained model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForPreTraining.from_pretrained('bert-base-uncased')

# Process text
inputs = tokenizer("Hello [MASK] world!", return_tensors="pt")
outputs = model(**inputs)

# Get predictions
mlm_logits = outputs.prediction_logits
nsp_logits = outputs.seq_relationship_logits