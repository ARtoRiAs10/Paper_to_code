# DPO — Direct Preference Optimization

Rafailov et al. 2023, arXiv:2305.18290.

- `model.py`: `dpo_loss` (closed-form loss), `DPOToyPolicy`, `toy_dpo_training`
- `test_model.py`: manual loss value, ln 2 at policy=ref, gradients, toy margin growth
- Run: `cd paper_implementations/05_transformers_llm/dpo && pytest test_model.py -v`
