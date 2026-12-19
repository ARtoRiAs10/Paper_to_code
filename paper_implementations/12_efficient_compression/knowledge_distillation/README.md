# Knowledge Distillation

Hinton, Vinyals & Dean 2015, arXiv:1503.02531.

- `model.py`: `distillation_loss` (`alpha * T²·KL(student/T ‖ teacher/T) +
  (1-alpha)·CE`), `TeacherNet`, `StudentNet`
- `test_model.py`: manual formula, temperature effect, student-only gradients,
  alpha semantics, student trains toward teacher
- Run: `cd paper_implementations/12_efficient_compression/knowledge_distillation && pytest test_model.py -v`
