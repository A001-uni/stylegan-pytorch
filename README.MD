StyleGAN Implementation in PyTorch

A PyTorch implementation of StyleGAN (Style-based Generative Adversarial Network) for high-quality image generation. This project implements the core concepts from NVIDIA's StyleGAN architecture including style-based generation, adaptive instance normalization (AdaIN), and noise injection.

Overview

StyleGAN revolutionized image generation by introducing a style-based generator architecture that provides unprecedented control over the generated images. This implementation includes:

Mapping Network: Maps latent code Z to intermediate latent space W

Style Modulation: Uses AdaIN to inject style information at each layer

Noise Injection: Adds stochastic variation for fine-grained details

Progressive Architecture: Hierarchical synthesis from 4x4 to 128x128 resolution

R1 Gradient Penalty: Regularizes the discriminator for stable training

Features

Complete StyleGAN generator with mapping network

Style-based synthesis with AdaIN layers

Stochastic noise injection

Truncation trick for quality control

R1 gradient penalty for discriminator regularization

Checkpoint saving/loading

Latent space interpolation

Training progress tracking with sample generation

Architecture
Latent Code (Z) → Mapping Network → Style Code (W)
                                          ↓
Constant Input (4x4) → StyleBlock → StyleBlock → ... → RGB Image (128x128)
                           ↑             ↑
                      Style (W)     Noise

Requirements

Python 3.8+

PyTorch 2.0+

CUDA-capable GPU (recommended)

See requirements.txt for complete dependencies.

Installation
# Clone the repository
git clone 

cd stylegan-pytorch

# Install dependencies
pip install -r requirements.txt

Usage
Prepare Your Dataset

Organize your images in a single directory:

your_dataset/
├── image1.jpg
├── image2.png
└── ...


Update the DATASET_PATH in the notebook:

DATASET_PATH = "path/to/your/dataset"

Training

Run all cells in the Jupyter notebook sequentially:

jupyter notebook StyleGAN.ipynb

Key Hyperparameters

IMG_SIZE: Target image resolution (default: 128)

Z_DIM: Latent space dimension (default: 512)

BATCH_SIZE: Batch size (default: 8)

EPOCHS: Number of training epochs (default: 100)

LR: Learning rate (default: 2e-3)

R1_LAMBDA: R1 regularization weight (default: 10.0)

Generate Images

After training, generate new images:

# Generate with truncation for better quality
sample_noise = get_truncated_noise(16, truncation=0.7)
sample_imgs = gen(sample_noise)

Latent Space Interpolation

Explore smooth transitions between generated images:

z1 = get_truncated_noise(1, truncation=0.7)
z2 = get_truncated_noise(1, truncation=0.7)
z_interp = interpolate_latents(z1, z2, steps=10)
imgs = gen(z_interp)

Training Tips

Start with a small dataset (1000–5000 images) to verify everything works

Use truncation (0.5–0.8) when generating final samples for better quality

Monitor discriminator loss — if it goes to zero, reduce learning rate

Save checkpoints regularly — training can take hours or days

Increase batch size if you have more VRAM (improves stability)

Expected Results

Early epochs (1–20): Blurry shapes and colors

Mid training (20–50): Recognizable features emerge

Later epochs (50+): Sharp, high-quality images with fine details

Training time depends on dataset size and GPU:

RTX 3090: ~2–5 hours for 50 epochs on 5K images

RTX 4090: ~1–3 hours for 50 epochs on 5K images

Limitations

Fixed resolution (128x128) — not progressive growing

No style mixing regularization

Simplified discriminator architecture

Memory intensive (requires ~8GB+ VRAM for batch size 8)

Future Improvements

Add progressive growing for higher resolutions

Implement style mixing regularization

Add FID score evaluation

Implement path length regularization (StyleGAN2)

Support for arbitrary resolutions

Mixed precision training

References

A Style-Based Generator Architecture for Generative Adversarial Networks (StyleGAN)

Analyzing and Improving the Image Quality of StyleGAN (StyleGAN2)

License

MIT License — feel free to use this code for your own projects.