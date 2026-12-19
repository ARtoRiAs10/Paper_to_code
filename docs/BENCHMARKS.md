# Benchmark Results

Generated: 2026-12-18 15:57:59
Total papers discovered: 67

## Summary

| Paper | Title | Params (M) | Latency mean (ms) | Throughput (samp/s) | Peak RSS (MB) | Input | Device |
|-------|-------|------------|-------------------|---------------------|---------------|-------|--------|
| 02_deep_learning_foundations/adamw | Adam: A Method for Stochastic Optimization (a | 0.00 | 0.04 | 408082 | 546 | x(16, 32) | cpu |
| 02_deep_learning_foundations/gru | Paper Title | 0.15 | 6.61 | 2421 | 549 | x(16, 10, 10) | cpu |
| 02_deep_learning_foundations/init_schemes | Understanding the Difficulty of Training Deep | 0.00 | 0.03 | 307604 | 549 | x(8, 32) | cpu |
| 02_deep_learning_foundations/layernorm_rmsnorm | Layer Normalization / Root Mean Square Layer  | 0.00 | 0.24 | 32668 | 550 | ids(8, 8) | cpu |
| 02_deep_learning_foundations/lstm | Paper Title | 0.05 | 4.39 | 3644 | 550 | x(16, 10, 10) | cpu |
| 03_cnn/densenet | Paper Title | 6.96 | 979.26 | 33 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/inception | Paper Title | 10.34 | 73.03 | 438 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/mobilenetv2 | Paper Title | 2.24 | 25.67 | 1247 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/resnet | Paper Title | 11.17 | 481.63 | 66 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/unet | Paper Title | 4.32 | 25.76 | 155 | 1831 | x(4, 3, 32, 32) | cpu |
| 03_cnn/vgg | Paper Title | 128.81 | 356.52 | 90 | 1994 | x(32, 3, 32, 32) | cpu |
| 04_rnn_sequence/seq2seq_bahdanau | Sequence to Sequence Learning with Neural Net | 0.02 | 1.25 | 1605 | 1994 | src,tgt(4) | cpu |
| 05_transformers_llm/bert | BERT: Pre-training of Deep Bidirectional Tran | 0.40 | 1.43 | 1402 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/deepseekmath | DeepSeekMath: Pushing the Limits of Mathemati | 0.01 | 0.35 | 5638 | 1994 | tokens(2,6) | cpu |
| 05_transformers_llm/dpo | Direct Preference Optimization: Your Language | 0.00 | 0.03 | 272274 | 1994 | tokens(8, 6) | cpu |
| 05_transformers_llm/gpt_mini | Improving Language Understanding by Generativ | 0.08 | 0.92 | 4363 | 1994 | tokens(4, 16) | cpu |
| 05_transformers_llm/llama | LLaMA: Open and Efficient Foundation Language | 0.65 | 2.58 | 774 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/llama2 | LLaMA 2: Open Foundation and Fine-Tuned Chat  | 0.62 | 2.76 | 724 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mamba | Mamba: Linear-Time Sequence Modeling with Sel | 0.35 | 6.29 | 318 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mistral | Mistral 7B | 0.62 | 2.87 | 696 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mixtral | Mixtral of Experts | 1.80 | 6.80 | 294 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/transformer | Attention Is All You Need | 1.12 | 44.70 | 358 | 1994 | src,tgt(16,64) | cpu |
| 06_vision_transformers/vit | An Image is Worth 16x16 Words: Transformers f | 0.08 | 1.15 | 6988 | 1994 | x(8, 3, 32, 32) | cpu |
| 07_generative_models/ddpm | Denoising Diffusion Probabilistic Models | 0.01 | 0.22 | 36479 | 1994 | x(8, 1, 8, 8) | cpu |
| 07_generative_models/vae | Auto-Encoding Variational Bayes | 0.21 | 0.23 | 35407 | 1994 | x(8, 1, 28, 28) | cpu |
| 08_self_supervised/clip | Learning Transferable Visual Models From Natu | 0.05 | 0.19 | 10389 | 1994 | images,tokens(8) | cpu |
| 09_graph_neural_networks/gat | Graph Attention Networks | 0.00 | 0.18 | 45238 | 1994 | graph(8,4) | cpu |
| 09_graph_neural_networks/gcn | Semi-Supervised Classification with Graph Con | 0.00 | 0.14 | 58259 | 1994 | graph(8,4) | cpu |
| 09_graph_neural_networks/graphsage | Inductive Representation Learning on Large Gr | 0.00 | 0.13 | 60694 | 1994 | graph(8,4) | cpu |
| 10_reinforcement_learning/value_based/double_dqn | Deep Reinforcement Learning with Double Q-Lea | 0.00 | 0.05 | 87036 | 1994 | obs(4, 4) | cpu |
| 10_reinforcement_learning/value_based/dueling_dqn | Dueling Network Architectures for Deep Reinfo | 0.00 | 0.10 | 41092 | 1994 | obs(4, 4) | cpu |
| 11_adversarial_robustness/fgsm | Explaining and Harnessing Adversarial Example | 0.00 | 0.40 | 9976 | 1994 | x(4, 3, 16, 16) | cpu |
| 11_adversarial_robustness/pgd | Towards Deep Learning Models Resistant to Adv | 0.00 | 0.36 | 11081 | 1994 | x(4, 3, 16, 16) | cpu |
| 12_efficient_compression/bitnet | BitNet: Scaling 1-bit Transformers for Large  | 0.65 | 4.74 | 422 | 1994 | tokens(2,32) | cpu |
| 12_efficient_compression/dora | DoRA: Weight-Decomposed Low-Rank Adaptation | 0.07 | 0.25 | 7883 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/flash_attention_2 | FlashAttention-2: Faster Attention with Bette | 0.07 | 0.54 | 3720 | 1994 | q,k,v (2,32,128) | cpu |
| 12_efficient_compression/lora | LoRA: Low-Rank Adaptation of Large Language M | 0.07 | 0.18 | 11282 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/mixture_of_depths | Mixture-of-Depths: Dynamically Allocating Com | 0.53 | 2.38 | 842 | 1994 | tokens(2,32) | cpu |
| 12_efficient_compression/qlora | QLoRA: Efficient Finetuning of Quantized LLMs | 0.00 | 0.88 | 2279 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/ring_attention | Ring Attention with Blockwise Transformers fo | 0.07 | 0.54 | 3691 | 1994 | x(2,32,128) | cpu |
| 15_time_series/patchtst | A Time Series is Worth 64 Words: Long-term Fo | 0.00 | 0.25 | 16105 | 1994 | x(4, 32, 1) | cpu |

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
| 10_reinforcement_learning/agentic_llm/cot_self_consistency | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/react | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/reflexion | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/agentic_llm/tree_of_thoughts | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/policy_gradient/ppo | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/policy_gradient/reinforce | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/value_based/dqn | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/value_based/q_learning | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/bias_variance | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/double_descent | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/no_free_lunch | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/scaling_laws | skipped | RuntimeError: no torch model entry point |
