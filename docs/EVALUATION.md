# Evaluation Report

Generated: 2026-12-19 08:47:43

## Repository inventory

- Papers with `paper.yaml`: **103**
- Status complete: **103/103**
- With per-paper tests: **103/103** (735 test functions)
- With README: **103/103**
- Benchmarked (built torch models): **65/103**

## Agentic & reasoning task metrics

| Paper | Task | Metric | Value | Details |
|-------|------|--------|-------|---------|
| 01_cot_self_consistency | toy-arithmetic | accuracy | 1.0 | 3/3 |
| 02_react | toy-tools | success_rate | 1.0 | 3/3, avg_steps=2.3 |
| 03_tree_of_thoughts | toy-grid | success_rate | 1.0 | path_len=4, nodes=23 |
| 04_reflexion | toy-number-guess | trials_to_success | 3 | reflexion_success=True, baseline_success=False |
| 05_toolformer | toy-annotation | helpful_call_rate | 1.0 | helpful=2, kept=2 |
| 06_rag | toy-retrieval | hit_rate@2 | 1.0 | 4/4 |
| 07_dpo | toy-preference | reward_margin | 2.173 | initial=0.000 |
| 08_grpo | toy-advantage-normalisation | normalised | 1.0 | mean0=True, std1=True |
| 05_transformers_llm/deepseekmath | toy-arithmetic-rl | final_reward | 0.719 | initial=0.031 |

## Paper inventory

| Paper | Status | Tests | README | Benchmark |
|-------|--------|-------|--------|-----------|
| 01_classic_ml/adaboost | complete | 1 | yes | skipped |
| 01_classic_ml/backpropagation | complete | 3 | yes | skipped |
| 01_classic_ml/gradient_boosting | complete | 2 | yes | skipped |
| 01_classic_ml/lda | complete | 3 | yes | skipped |
| 01_classic_ml/perceptron | complete | 2 | yes | skipped |
| 01_classic_ml/random_forest | complete | 2 | yes | skipped |
| 01_classic_ml/svm | complete | 1 | yes | skipped |
| 02_deep_learning_foundations/adamw | complete | 6 | yes | ok |
| 02_deep_learning_foundations/batchnorm | complete | 3 | yes | skipped |
| 02_deep_learning_foundations/dropout | complete | 3 | yes | skipped |
| 02_deep_learning_foundations/gru | complete | 12 | yes | ok |
| 02_deep_learning_foundations/init_schemes | complete | 7 | yes | ok |
| 02_deep_learning_foundations/layernorm_rmsnorm | complete | 7 | yes | ok |
| 02_deep_learning_foundations/lstm | complete | 12 | yes | ok |
| 03_cnn/alexnet | complete | 3 | yes | skipped |
| 03_cnn/densenet | complete | 12 | yes | ok |
| 03_cnn/inception | complete | 13 | yes | ok |
| 03_cnn/lenet | complete | 3 | yes | skipped |
| 03_cnn/mobilenetv2 | complete | 12 | yes | ok |
| 03_cnn/resnet | complete | 17 | yes | ok |
| 03_cnn/unet | complete | 12 | yes | ok |
| 03_cnn/vgg | complete | 16 | yes | ok |
| 04_rnn_sequence/seq2seq_bahdanau | complete | 6 | yes | ok |
| 05_transformers_llm/bert | complete | 5 | yes | ok |
| 05_transformers_llm/deepseekmath | complete | 28 | yes | ok |
| 05_transformers_llm/dpo | complete | 6 | yes | ok |
| 05_transformers_llm/gpt_mini | complete | 6 | yes | ok |
| 05_transformers_llm/llama | complete | 27 | yes | ok |
| 05_transformers_llm/llama2 | complete | 14 | yes | ok |
| 05_transformers_llm/mamba | complete | 26 | yes | ok |
| 05_transformers_llm/mistral | complete | 22 | yes | ok |
| 05_transformers_llm/mixtral | complete | 29 | yes | ok |
| 05_transformers_llm/rag | complete | 6 | yes | skipped |
| 05_transformers_llm/transformer | complete | 20 | yes | ok |
| 06_vision_transformers/convnext | complete | 5 | yes | ok |
| 06_vision_transformers/deit | complete | 5 | yes | ok |
| 06_vision_transformers/swin | complete | 5 | yes | ok |
| 06_vision_transformers/vit | complete | 5 | yes | ok |
| 07_generative_models/consistency_models | complete | 5 | yes | ok |
| 07_generative_models/dcgan | complete | 5 | yes | ok |
| 07_generative_models/ddim | complete | 6 | yes | ok |
| 07_generative_models/ddpm | complete | 6 | yes | ok |
| 07_generative_models/dit | complete | 5 | yes | ok |
| 07_generative_models/flow_matching | complete | 5 | yes | ok |
| 07_generative_models/gan | complete | 3 | yes | skipped |
| 07_generative_models/vae | complete | 6 | yes | ok |
| 07_generative_models/vq_vae | complete | 6 | yes | ok |
| 07_generative_models/wgan_gp | complete | 4 | yes | ok |
| 08_self_supervised/byol | complete | 6 | yes | ok |
| 08_self_supervised/clip | complete | 5 | yes | ok |
| 08_self_supervised/dino | complete | 7 | yes | ok |
| 08_self_supervised/mae | complete | 5 | yes | ok |
| 08_self_supervised/simclr | complete | 6 | yes | ok |
| 08_self_supervised/word2vec | complete | 3 | yes | skipped |
| 09_graph_neural_networks/deepwalk | complete | 6 | yes | skipped |
| 09_graph_neural_networks/egnn | complete | 5 | yes | ok |
| 09_graph_neural_networks/gat | complete | 4 | yes | ok |
| 09_graph_neural_networks/gcn | complete | 4 | yes | ok |
| 09_graph_neural_networks/gin | complete | 5 | yes | ok |
| 09_graph_neural_networks/graphsage | complete | 4 | yes | ok |
| 09_graph_neural_networks/node2vec | complete | 6 | yes | skipped |
| 10_reinforcement_learning/actor_critic/sac | complete | 6 | yes | skipped |
| 10_reinforcement_learning/actor_critic/td3 | complete | 5 | yes | skipped |
| 10_reinforcement_learning/agentic_llm/cot_self_consistency | complete | 5 | yes | skipped |
| 10_reinforcement_learning/agentic_llm/lats | complete | 5 | yes | skipped |
| 10_reinforcement_learning/agentic_llm/react | complete | 6 | yes | skipped |
| 10_reinforcement_learning/agentic_llm/reflexion | complete | 5 | yes | skipped |
| 10_reinforcement_learning/agentic_llm/toolformer | complete | 5 | yes | skipped |
| 10_reinforcement_learning/agentic_llm/tree_of_thoughts | complete | 5 | yes | skipped |
| 10_reinforcement_learning/offline_rl/decision_transformer | complete | 5 | yes | skipped |
| 10_reinforcement_learning/policy_gradient/ppo | complete | 5 | yes | skipped |
| 10_reinforcement_learning/policy_gradient/reinforce | complete | 4 | yes | skipped |
| 10_reinforcement_learning/value_based/double_dqn | complete | 6 | yes | ok |
| 10_reinforcement_learning/value_based/dqn | complete | 3 | yes | skipped |
| 10_reinforcement_learning/value_based/dueling_dqn | complete | 5 | yes | ok |
| 10_reinforcement_learning/value_based/prioritized_replay | complete | 5 | yes | skipped |
| 10_reinforcement_learning/value_based/q_learning | complete | 3 | yes | skipped |
| 11_adversarial_robustness/cw | complete | 5 | yes | skipped |
| 11_adversarial_robustness/fgsm | complete | 5 | yes | ok |
| 11_adversarial_robustness/pgd | complete | 5 | yes | ok |
| 11_adversarial_robustness/randomized_smoothing | complete | 6 | yes | skipped |
| 11_adversarial_robustness/trades | complete | 4 | yes | skipped |
| 12_efficient_compression/bitnet | complete | 8 | yes | ok |
| 12_efficient_compression/dora | complete | 7 | yes | ok |
| 12_efficient_compression/flash_attention_2 | complete | 13 | yes | ok |
| 12_efficient_compression/knowledge_distillation | complete | 5 | yes | ok |
| 12_efficient_compression/lora | complete | 19 | yes | ok |
| 12_efficient_compression/mixture_of_depths | complete | 8 | yes | ok |
| 12_efficient_compression/pruning | complete | 5 | yes | ok |
| 12_efficient_compression/qat | complete | 5 | yes | ok |
| 12_efficient_compression/qlora | complete | 15 | yes | ok |
| 12_efficient_compression/ring_attention | complete | 11 | yes | ok |
| 12_efficient_compression/speculative_decoding | complete | 5 | yes | skipped |
| 13_multimodal/llava | complete | 5 | yes | ok |
| 13_multimodal/sam | complete | 5 | yes | ok |
| 14_speech_audio/wavenet | complete | 4 | yes | ok |
| 15_time_series/informer | complete | 4 | yes | ok |
| 15_time_series/nbeats | complete | 5 | yes | ok |
| 15_time_series/patchtst | complete | 5 | yes | ok |
| 17_theory_analysis/bias_variance | complete | 4 | yes | skipped |
| 17_theory_analysis/double_descent | complete | 6 | yes | skipped |
| 17_theory_analysis/no_free_lunch | complete | 4 | yes | skipped |
| 17_theory_analysis/scaling_laws | complete | 5 | yes | skipped |
