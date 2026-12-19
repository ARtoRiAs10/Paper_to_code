# Benchmark Results

Generated: 2026-12-19 08:28:31
Total papers discovered: 103

## Summary

| Paper | Title | Params (M) | Latency mean (ms) | Throughput (samp/s) | Peak RSS (MB) | Input | Device |
|-------|-------|------------|-------------------|---------------------|---------------|-------|--------|
| 02_deep_learning_foundations/adamw | Adam: A Method for Stochastic Optimization (a | 0.00 | 0.03 | 528562 | 546 | x(16, 32) | cpu |
| 02_deep_learning_foundations/gru | Paper Title | 0.15 | 6.59 | 2428 | 549 | x(16, 10, 10) | cpu |
| 02_deep_learning_foundations/init_schemes | Understanding the Difficulty of Training Deep | 0.00 | 0.04 | 187411 | 550 | x(8, 32) | cpu |
| 02_deep_learning_foundations/layernorm_rmsnorm | Layer Normalization / Root Mean Square Layer  | 0.00 | 0.24 | 33874 | 550 | ids(8, 8) | cpu |
| 02_deep_learning_foundations/lstm | Paper Title | 0.05 | 4.24 | 3774 | 551 | x(16, 10, 10) | cpu |
| 03_cnn/densenet | Paper Title | 6.96 | 960.45 | 33 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/inception | Paper Title | 10.34 | 71.28 | 449 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/mobilenetv2 | Paper Title | 2.24 | 24.86 | 1287 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/resnet | Paper Title | 11.17 | 472.85 | 68 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/unet | Paper Title | 4.32 | 25.00 | 160 | 1831 | x(4, 3, 32, 32) | cpu |
| 03_cnn/vgg | Paper Title | 128.81 | 353.39 | 91 | 1994 | x(32, 3, 32, 32) | cpu |
| 04_rnn_sequence/seq2seq_bahdanau | Sequence to Sequence Learning with Neural Net | 0.02 | 1.31 | 1524 | 1994 | src,tgt(4) | cpu |
| 05_transformers_llm/bert | BERT: Pre-training of Deep Bidirectional Tran | 0.40 | 1.45 | 1381 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/deepseekmath | DeepSeekMath: Pushing the Limits of Mathemati | 0.01 | 0.33 | 6147 | 1994 | tokens(2,6) | cpu |
| 05_transformers_llm/dpo | Direct Preference Optimization: Your Language | 0.00 | 0.02 | 351133 | 1994 | tokens(8, 6) | cpu |
| 05_transformers_llm/gpt_mini | Improving Language Understanding by Generativ | 0.08 | 0.87 | 4574 | 1994 | tokens(4, 16) | cpu |
| 05_transformers_llm/llama | LLaMA: Open and Efficient Foundation Language | 0.65 | 3.09 | 648 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/llama2 | LLaMA 2: Open Foundation and Fine-Tuned Chat  | 0.62 | 2.40 | 834 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mamba | Mamba: Linear-Time Sequence Modeling with Sel | 0.35 | 6.95 | 288 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mistral | Mistral 7B | 0.62 | 2.66 | 751 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mixtral | Mixtral of Experts | 1.80 | 6.60 | 303 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/transformer | Attention Is All You Need | 1.12 | 48.89 | 327 | 1994 | src,tgt(16,64) | cpu |
| 06_vision_transformers/convnext | A ConvNet for the 2020s (ConvNeXt) | 0.02 | 1.37 | 2919 | 1994 | x(4, 3, 32, 32) | cpu |
| 06_vision_transformers/deit | Training data-efficient image transformers &  | 0.08 | 1.22 | 3288 | 1994 | x(4, 3, 32, 32) | cpu |
| 06_vision_transformers/swin | Swin Transformer: Hierarchical Vision Transfo | 0.07 | 1.72 | 2326 | 1994 | x(4, 3, 32, 32) | cpu |
| 06_vision_transformers/vit | An Image is Worth 16x16 Words: Transformers f | 0.08 | 1.50 | 5337 | 1994 | x(8, 3, 32, 32) | cpu |
| 07_generative_models/consistency_models | Consistency Models | 0.01 | 0.15 | 26736 | 1994 | x(4, 32),t | cpu |
| 07_generative_models/dcgan | Unsupervised Representation Learning with Dee | 0.07 | 1.07 | 3733 | 1994 | z(4, 32) | cpu |
| 07_generative_models/ddim | Denoising Diffusion Implicit Models (DDIM) | 0.01 | 0.22 | 17879 | 1994 | x(4, 1, 8, 8) | cpu |
| 07_generative_models/ddpm | Denoising Diffusion Probabilistic Models | 0.01 | 0.21 | 37634 | 1994 | x(8, 1, 8, 8) | cpu |
| 07_generative_models/dit | Scalable Diffusion Models with Transformers ( | 0.04 | 1.07 | 3749 | 1994 | x(4, 1, 8, 8),t | cpu |
| 07_generative_models/flow_matching | Flow Matching for Generative Modeling | 0.01 | 0.14 | 29512 | 1994 | x(4, 32) | cpu |
| 07_generative_models/vae | Auto-Encoding Variational Bayes | 0.21 | 0.22 | 36543 | 1994 | x(8, 1, 28, 28) | cpu |
| 07_generative_models/vq_vae | Neural Discrete Representation Learning (VQ-V | 0.01 | 0.29 | 13791 | 1994 | x(4, 1, 8, 8) | cpu |
| 07_generative_models/wgan_gp | Improved Training of Wasserstein GANs (WGAN-G | 0.07 | 1.00 | 3981 | 1994 | z(4, 32) | cpu |
| 08_self_supervised/byol | Bootstrap Your Own Latent: A New Approach to  | 0.02 | 0.50 | 7963 | 1994 | x1,x2(4,64) | cpu |
| 08_self_supervised/clip | Learning Transferable Visual Models From Natu | 0.05 | 0.21 | 9654 | 1994 | images,tokens(8) | cpu |
| 08_self_supervised/dino | Emerging Properties in Self-Supervised Vision | 0.02 | 0.54 | 7373 | 1994 | x1,x2(4,64) | cpu |
| 08_self_supervised/mae | Masked Autoencoders Are Scalable Vision Learn | 0.02 | 0.59 | 6798 | 1994 | x(4, 3, 32, 32) | cpu |
| 08_self_supervised/simclr | A Simple Framework for Contrastive Learning o | 0.01 | 0.25 | 16079 | 1994 | x1,x2(4,64) | cpu |
| 09_graph_neural_networks/egnn | E(n) Equivariant Graph Neural Networks (EGNN) | 0.00 | 0.69 | 2917 | 1994 | h,coords,adj | cpu |
| 09_graph_neural_networks/gat | Graph Attention Networks | 0.00 | 0.17 | 46850 | 1994 | graph(8,4) | cpu |
| 09_graph_neural_networks/gcn | Semi-Supervised Classification with Graph Con | 0.00 | 0.10 | 76672 | 1994 | graph(8,4) | cpu |
| 09_graph_neural_networks/gin | How Powerful are Graph Neural Networks? (GIN) | 0.00 | 0.10 | 77142 | 1994 | graph(8,4) | cpu |
| 09_graph_neural_networks/graphsage | Inductive Representation Learning on Large Gr | 0.00 | 0.13 | 59628 | 1994 | graph(8,4) | cpu |
| 10_reinforcement_learning/value_based/double_dqn | Deep Reinforcement Learning with Double Q-Lea | 0.00 | 0.04 | 101202 | 1994 | obs(4, 4) | cpu |
| 10_reinforcement_learning/value_based/dueling_dqn | Dueling Network Architectures for Deep Reinfo | 0.00 | 0.09 | 42934 | 1994 | obs(4, 4) | cpu |
| 11_adversarial_robustness/fgsm | Explaining and Harnessing Adversarial Example | 0.00 | 0.37 | 10805 | 1994 | x(4, 3, 16, 16) | cpu |
| 11_adversarial_robustness/pgd | Towards Deep Learning Models Resistant to Adv | 0.00 | 0.37 | 10742 | 1994 | x(4, 3, 16, 16) | cpu |
| 12_efficient_compression/bitnet | BitNet: Scaling 1-bit Transformers for Large  | 0.65 | 4.94 | 405 | 1994 | tokens(2,32) | cpu |
| 12_efficient_compression/dora | DoRA: Weight-Decomposed Low-Rank Adaptation | 0.07 | 0.31 | 6419 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/flash_attention_2 | FlashAttention-2: Faster Attention with Bette | 0.07 | 0.54 | 3742 | 1994 | q,k,v (2,32,128) | cpu |
| 12_efficient_compression/knowledge_distillation | Distilling the Knowledge in a Neural Network | 0.00 | 0.03 | 155529 | 1994 | x(4, 8) | cpu |
| 12_efficient_compression/lora | LoRA: Low-Rank Adaptation of Large Language M | 0.07 | 0.17 | 11618 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/mixture_of_depths | Mixture-of-Depths: Dynamically Allocating Com | 0.53 | 2.30 | 869 | 1994 | tokens(2,32) | cpu |
| 12_efficient_compression/pruning | The Lottery Ticket Hypothesis / Pruning neura | 0.00 | 0.04 | 107071 | 1994 | x(4, 8) | cpu |
| 12_efficient_compression/qat | Quantization and Training of Neural Networks  | 0.00 | 0.20 | 20133 | 1994 | x(4, 8) | cpu |
| 12_efficient_compression/qlora | QLoRA: Efficient Finetuning of Quantized LLMs | 0.00 | 0.81 | 2464 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/ring_attention | Ring Attention with Blockwise Transformers fo | 0.07 | 0.52 | 3857 | 1994 | x(2,32,128) | cpu |
| 13_multimodal/llava | Visual Instruction Tuning (LLaVA) | 0.02 | 0.61 | 3300 | 1994 | images,ids | cpu |
| 13_multimodal/sam | Segment Anything (SAM) | 0.00 | 0.56 | 3562 | 1994 | images,points,labels | cpu |
| 14_speech_audio/wavenet | WaveNet: A Generative Model for Raw Audio | 0.01 | 2.13 | 941 | 1994 | x(2, 1, 32) | cpu |
| 15_time_series/informer | Informer: Beyond Efficient Transformer for Lo | 0.01 | 0.50 | 7975 | 1994 | x(4, 32) | cpu |
| 15_time_series/nbeats | N-BEATS: Neural basis expansion analysis for  | 0.00 | 0.16 | 25274 | 1994 | x(4, 24) | cpu |
| 15_time_series/patchtst | A Time Series is Worth 64 Words: Long-term Fo | 0.00 | 0.23 | 17092 | 1994 | x(4, 32, 1) | cpu |

## Skipped / Errors

| Paper | Status | Reason |
|-------|--------|--------|
| 01_classic_ml/adaboost | skipped | RuntimeError: no torch model entry point |
| 01_classic_ml/backpropagation | skipped | RuntimeError: no torch model entry point |
| 01_classic_ml/gradient_boosting | skipped | RuntimeError: no torch model entry point |
| 01_classic_ml/lda | skipped | RuntimeError: no torch model entry point |
| 01_classic_ml/perceptron | skipped | RuntimeError: no torch model entry point |
| 01_classic_ml/random_forest | skipped | RuntimeError: no torch model entry point |
| 01_classic_ml/svm | skipped | RuntimeError: no torch model entry point |
| 02_deep_learning_foundations/batchnorm | skipped | RuntimeError: no torch model entry point |
| 02_deep_learning_foundations/dropout | skipped | RuntimeError: no torch model entry point |
| 03_cnn/alexnet | skipped | RuntimeError: no torch model entry point |
| 03_cnn/lenet | skipped | RuntimeError: no torch model entry point |
| 05_transformers_llm/rag | skipped | RuntimeError: no torch model entry point |
| 07_generative_models/gan | skipped | RuntimeError: no torch model entry point |
| 08_self_supervised/word2vec | skipped | RuntimeError: no torch model entry point |
| 09_graph_neural_networks/deepwalk | skipped | RuntimeError: no torch model entry point |
| 09_graph_neural_networks/node2vec | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/actor_critic/sac | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/actor_critic/td3 | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/cot_self_consistency | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/lats | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/react | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/reflexion | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/toolformer | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/tree_of_thoughts | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/offline_rl/decision_transformer | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/policy_gradient/ppo | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/policy_gradient/reinforce | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/value_based/dqn | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/value_based/prioritized_replay | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/value_based/q_learning | skipped | RuntimeError: no torch model entry point |
| 11_adversarial_robustness/cw | skipped | RuntimeError: no torch model entry point |
| 11_adversarial_robustness/randomized_smoothing | skipped | RuntimeError: no torch model entry point |
| 11_adversarial_robustness/trades | skipped | RuntimeError: no torch model entry point |
| 12_efficient_compression/speculative_decoding | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/bias_variance | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/double_descent | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/no_free_lunch | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/scaling_laws | skipped | RuntimeError: no torch model entry point |
