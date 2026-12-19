# WaveNet

van den Oord et al. 2016, arXiv:1609.03499.

- `model.py`: `CausalConv1d` (left padding), `WaveNetBlock` (dilated causal conv
  + tanh·sigmoid gating + residual & skip connections), `WaveNet` stack with
  exponential dilations, receptive-field calculation
- `test_model.py`: causal conv causality, end-to-end causality, shapes /
  receptive field, gradients
- Run: `cd paper_implementations/14_speech_audio/wavenet && pytest test_model.py -v`
