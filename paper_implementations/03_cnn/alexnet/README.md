# AlexNet

Krizhevsky, Sutskever & Hinton 2012: ImageNet classification with deep CNNs.

- `AlexNet.py`: PyTorch `AlexNet` (5 conv layers, ReLU, max-pool,
  AdaptiveAvgPool, 3-layer classifier); training loop guarded under `__main__`
- `AlexNet2.py`, `pretrained.py`: additional/PyTorch hub reference versions
- `test_model.py`: forward shape, layer structure, gradients
- Run: `cd paper_implementations/03_cnn/alexnet && pytest test_model.py -v`
