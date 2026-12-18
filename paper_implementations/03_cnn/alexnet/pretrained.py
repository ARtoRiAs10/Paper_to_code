import torchvision.models as models

# Load pretrained AlexNet
model = models.alexnet(pretrained=True)
print(model)