# LeNet-5

LeCun et al. 1998: gradient-based learning applied to document recognition.

- `LeNet2.py`: PyTorch `LeNet5` (2 conv + avg-pool + 3 FC layers)
- `LeNet.py`: NumPy from-scratch `LeNet5` skeleton
- `test_model.py`: PyTorch forward shape / gradients, NumPy parameter shapes
- Run: `cd paper_implementations/03_cnn/lenet && pytest test_model.py -v`
