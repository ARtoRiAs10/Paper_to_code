# Sprint C — Fill the Biggest Empty Fields

Prioritised by impact × effort. Every new paper follows `_template/` and
includes `paper.yaml`, model, tests, eval, README.

## `06_vision_transformers` (empty)

| Paper | Year | arXiv | Priority |
|-------|------|-------|----------|
| ViT — An Image is Worth 16×16 Words | 2020 | 2010.11929 | P0 |
| DeiT — Training data-efficient image transformers | 2020 | 2012.12877 | P1 |
| Swin Transformer | 2021 | 2103.14030 | P0 |
| MAE — Masked Autoencoders | 2021 | 2111.06377 | P1 |
| DINOv2 | 2024 | 2304.07193 | P1 |

## `13_multimodal` (empty)

| Paper | Year | arXiv | Priority |
|-------|------|-------|----------|
| CLIP | 2021 | 2103.00020 | P0 |
| LLaVA — Visual Instruction Tuning | 2023 | 2304.08485 | P0 |
| SAM — Segment Anything | 2023 | 2304.02643 | P1 |
| BLIP-2 | 2023 | 2301.12597 | P1 |
| SigLIP | 2023 | 2303.15343 | P1 |

## `08_self_supervised` (1 paper)

SimCLR (2002.05709), MoCo (1911.05722), BYOL (2006.07733),
DINO (2104.14294), MAE (2111.06377).

## `07_generative_models` (1 paper)

VAE (1312.6114), **DDPM** (2006.11239), DDIM (2010.02502),
Latent Diffusion / SD (2112.10752), DiT (2212.09748),
Flow Matching (2210.02747), Consistency Models (2303.01469).

## `09_graph_neural_networks` (empty)

**GCN** (1609.02907), **GAT** (1710.10903), GraphSAGE (1706.02216),
GIN (1810.00826), Graphormer (2106.05234), TGN (2006.10637).

## `11_adversarial_robustness` (empty)

**FGSM** (1412.6572), **PGD** (1706.06083), TRADES (1901.08573),
C&W (1608.04644), AutoAttack (2003.01690), randomized smoothing (1902.02918).

## `04_rnn_sequence` (empty)

Seq2Seq (1409.3215), Bahdanau attention (1409.0473),
RWKV (2305.13048), RetNet (2307.09288), xLSTM (2405.04517).

## `14_speech_audio`, `15_time_series`, `16_rl_trading`

Whisper (2212.04356), wav2vec 2.0 (2006.11477), WaveNet (1609.03499);
N-BEATS (1905.10437), PatchTST (2211.14730), Informer (2012.07436);
FinRL / PPO-SAC trading agents + backtester.

## Definition of Done

- [ ] ViT and CLIP implemented + benchmarked (highest impact)
- [ ] DDPM + Flow Matching implemented
- [ ] GCN + GAT implemented
- [ ] FGSM + PGD implemented
- [ ] each gets a site page, eval metric, and 3D benchmark entry
