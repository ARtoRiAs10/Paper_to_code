class BertForPreTraining(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = BertModel(config)
        self.cls = nn.Linear(config.hidden_size, 2)  # NSP head
        self.mlm_head = nn.Linear(config.hidden_size, config.vocab_size)  # MLM head
        
    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        outputs = self.bert(input_ids, token_type_ids, attention_mask)
        pooled_output = outputs[:, 0]  # [CLS] token
        
        # MLM predictions
        mlm_logits = self.mlm_head(outputs)
        # NSP prediction
        nsp_logits = self.cls(pooled_output)
        
        return mlm_logits, nsp_logits