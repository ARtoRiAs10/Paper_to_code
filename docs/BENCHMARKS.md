# Benchmark Results

Generated: 2026-12-18 15:10:17
Total papers discovered: 42

## Summary

| Paper | Title | Params (M) | Latency mean (ms) | Throughput (samp/s) | Peak RSS (MB) | Input | Device |
|-------|-------|------------|-------------------|---------------------|---------------|-------|--------|
| 02_deep_learning_foundations/gru | Paper Title | 0.15 | 6.77 | 2362 | 548 | x(16, 10, 10) | cpu |
| 02_deep_learning_foundations/lstm | Paper Title | 0.05 | 4.51 | 3544 | 548 | x(16, 10, 10) | cpu |
| 03_cnn/densenet | Paper Title | 6.96 | 980.03 | 33 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/inception | Paper Title | 10.34 | 77.67 | 412 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/mobilenetv2 | Paper Title | 2.24 | 27.23 | 1175 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/resnet | Paper Title | 11.17 | 485.62 | 66 | 1831 | x(32, 3, 32, 32) | cpu |
| 03_cnn/unet | Paper Title | 4.32 | 26.17 | 153 | 1831 | x(4, 3, 32, 32) | cpu |
| 03_cnn/vgg | Paper Title | 128.81 | 356.94 | 90 | 1994 | x(32, 3, 32, 32) | cpu |
| 05_transformers_llm/bert | BERT: Pre-training of Deep Bidirectional Tran | 0.40 | 1.54 | 1295 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/deepseekmath | DeepSeekMath: Pushing the Limits of Mathemati | 0.01 | 0.33 | 6069 | 1994 | tokens(2,6) | cpu |
| 05_transformers_llm/llama | LLaMA: Open and Efficient Foundation Language | 0.65 | 2.64 | 756 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/llama2 | LLaMA 2: Open Foundation and Fine-Tuned Chat  | 0.62 | 2.50 | 799 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mamba | Mamba: Linear-Time Sequence Modeling with Sel | 0.35 | 6.33 | 316 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mistral | Mistral 7B | 0.62 | 2.57 | 778 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/mixtral | Mixtral of Experts | 1.80 | 6.34 | 316 | 1994 | tokens(2,32) | cpu |
| 05_transformers_llm/transformer | Attention Is All You Need | 1.12 | 46.17 | 346 | 1994 | src,tgt(16,64) | cpu |
| 12_efficient_compression/bitnet | BitNet: Scaling 1-bit Transformers for Large  | 0.65 | 4.63 | 432 | 1994 | tokens(2,32) | cpu |
| 12_efficient_compression/dora | DoRA: Weight-Decomposed Low-Rank Adaptation | 0.07 | 0.33 | 6086 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/flash_attention_2 | FlashAttention-2: Faster Attention with Bette | 0.07 | 0.58 | 3456 | 1994 | q,k,v (2,32,128) | cpu |
| 12_efficient_compression/lora | LoRA: Low-Rank Adaptation of Large Language M | 0.07 | 0.18 | 10878 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/mixture_of_depths | Mixture-of-Depths: Dynamically Allocating Com | 0.53 | 2.27 | 880 | 1994 | tokens(2,32) | cpu |
| 12_efficient_compression/qlora | QLoRA: Efficient Finetuning of Quantized LLMs | 0.00 | 0.96 | 2089 | 1994 | x(2,10,128) | cpu |
| 12_efficient_compression/ring_attention | Ring Attention with Blockwise Transformers fo | 0.07 | 0.55 | 3661 | 1994 | x(2,32,128) | cpu |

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
| 07_generative_models/gan | skipped | RuntimeError: no torch model entry point |
| 08_self_supervised/word2vec | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/policy_gradient/ppo | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/policy_gradient/reinforce | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/value_based/dqn | skipped | RuntimeError: no torch model entry point |
| 10_reinforcement_learning/value_based/q_learning | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/bias_variance | skipped | RuntimeError: no torch model entry point |
| 17_theory_analysis/no_free_lunch | skipped | RuntimeError: no torch model entry point |
