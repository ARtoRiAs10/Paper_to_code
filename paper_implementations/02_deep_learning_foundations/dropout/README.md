# Dropout

Srivastava et al. 2014: preventing co-adaptation by randomly dropping units.

- `Dropout.py`: NumPy `Dropout` (inverted dropout mask, eval identity, backward)
- `Dropout1.py`, `Dropout2.py`: additional reference variants
- `test_model.py`: zero fraction + scaling, eval identity, backward mask
- Run: `cd paper_implementations/02_deep_learning_foundations/dropout && pytest test_model.py -v`
