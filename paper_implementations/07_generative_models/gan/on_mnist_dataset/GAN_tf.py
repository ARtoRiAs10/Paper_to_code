"""
DCGAN on MNIST — PyTorch Implementation

Reference: "Unsupervised Representation Learning with Deep Convolutional
Generative Adversarial Networks" (Radford et al., 2015)
arXiv: 1511.06434
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os


# ============================================================
# Hyperparameters
# ============================================================
latent_dim = 100
batch_size = 128
epochs = 50
lr = 2e-4
beta1 = 0.5
beta2 = 0.999
img_shape = (1, 28, 28)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Models
# ============================================================

class Generator(nn.Module):
    """DCGAN Generator for MNIST (1x28x28)."""

    def __init__(self, latent_dim=100, ngf=64, channels=1):
        super().__init__()
        self.main = nn.Sequential(
            # Input: (latent_dim) x 1 x 1
            nn.ConvTranspose2d(latent_dim, ngf * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # State: (ngf*4) x 4 x 4
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # State: (ngf*2) x 8 x 8
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # State: (ngf) x 16 x 16
            nn.ConvTranspose2d(ngf, channels, 4, 2, 1, bias=False),
            nn.Tanh()
            # Output: (channels) x 28 x 28 (need 32x32, so adjust for MNIST)
        )

        # For 28x28, we need different architecture
        self.main_28 = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, ngf * 4, 3, 1, 0, bias=False),  # 3x3
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 5, 2, 1, bias=False),    # 7x7
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),         # 14x14
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf, channels, 4, 2, 1, bias=False),        # 28x28
            nn.Tanh()
        )

    def forward(self, x):
        return self.main_28(x)


class Discriminator(nn.Module):
    """DCGAN Discriminator for MNIST."""

    def __init__(self, channels=1, ndf=64):
        super().__init__()
        self.main = nn.Sequential(
            # Input: (channels) x 28 x 28
            nn.Conv2d(channels, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (ndf) x 14 x 14
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (ndf*2) x 7 x 7
            nn.Conv2d(ndf * 2, ndf * 4, 5, 1, 0, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (ndf*4) x 3 x 3
            nn.Conv2d(ndf * 4, 1, 3, 1, 0, bias=False),
            nn.Sigmoid()
            # Output: 1 x 1 x 1
        )

    def forward(self, x):
        return self.main(x).view(-1, 1)


# ============================================================
# Weight Initialization (DCGAN style)
# ============================================================
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# ============================================================
# Data
# ============================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),  # [-1, 1] for Tanh
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)


# ============================================================
# Training
# ============================================================
def train():
    # Models
    netG = Generator(latent_dim).to(device)
    netD = Discriminator().to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    # Loss & Optimizers
    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, beta2))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, beta2))

    # Fixed noise for visualization
    fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)

    # Output directories
    os.makedirs('./results', exist_ok=True)
    os.makedirs('./checkpoints', exist_ok=True)

    print(f"Training on {device}")
    print(f"Generator params: {sum(p.numel() for p in netG.parameters()):,}")
    print(f"Discriminator params: {sum(p.numel() for p in netD.parameters()):,}")

    for epoch in range(epochs):
        for i, (real_imgs, _) in enumerate(train_loader):
            real_imgs = real_imgs.to(device)
            batch_size_curr = real_imgs.size(0)

            # Labels
            real_labels = torch.ones(batch_size_curr, 1, device=device)
            fake_labels = torch.zeros(batch_size_curr, 1, device=device)

            # ---------------------
            # Train Discriminator
            # ---------------------
            netD.zero_grad()

            # Real images
            output = netD(real_imgs)
            loss_D_real = criterion(output, real_labels)

            # Fake images
            noise = torch.randn(batch_size_curr, latent_dim, 1, 1, device=device)
            fake_imgs = netG(noise)
            output = netD(fake_imgs.detach())
            loss_D_fake = criterion(output, fake_labels)

            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            optimizerD.step()

            # -----------------
            # Train Generator
            # -----------------
            netG.zero_grad()
            output = netD(fake_imgs)
            loss_G = criterion(output, real_labels)  # Generator wants D to think fake is real
            loss_G.backward()
            optimizerG.step()

            # Logging
            if i % 100 == 0:
                print(f"[{epoch}/{epochs}][{i}/{len(train_loader)}] "
                      f"Loss_D: {loss_D.item():.4f} Loss_G: {loss_G.item():.4f}")

        # Save samples
        with torch.no_grad():
            fake = netG(fixed_noise).detach().cpu()
            save_image(fake, f'./results/epoch_{epoch:03d}.png', normalize=True, nrow=8)

        # Save checkpoints
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'netG': netG.state_dict(),
                'netD': netD.state_dict(),
                'optimizerG': optimizerG.state_dict(),
                'optimizerD': optimizerD.state_dict(),
            }, f'./checkpoints/dcgan_epoch_{epoch}.pt')

    print("Training complete!")


# ============================================================
# Inference
# ============================================================
def generate_samples(checkpoint_path, num_samples=16):
    """Generate samples from trained generator."""
    netG = Generator(latent_dim).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    netG.load_state_dict(checkpoint['netG'])
    netG.eval()

    with torch.no_grad():
        noise = torch.randn(num_samples, latent_dim, 1, 1, device=device)
        samples = netG(noise).cpu()
        # Denormalize from [-1, 1] to [0, 1]
        samples = (samples + 1) / 2
        save_image(samples, './results/generated_samples.png', nrow=4)
        print(f"Generated {num_samples} samples saved to ./results/generated_samples.png")


if __name__ == "__main__":
    train()
    # To generate samples after training:
    # generate_samples('./checkpoints/dcgan_epoch_49.pt')