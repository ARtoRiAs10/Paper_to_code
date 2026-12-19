# Sprint D — Engineering & Quality

## 1. CI / quality gates

- [ ] `.github/workflows/ci.yml`: lint + unit tests + all per-paper tests + smoke
- [ ] nightly workflow: `benchmark_all.py` + `evaluate_all.py`
- [ ] coverage ≥ 90 % (currently per-paper tests are run per folder)
- [ ] fix remaining `_template` placeholders in legacy scripts
- [ ] remove `ml_research_paper/` legacy shims once imports are migrated

## 2. Website upgrades (`scripts/build_site.py`)

- [x] labml.ai-style annotated pages, LaTeX equations, benchmark page, 3D art
- [x] Roadmap page (`site/roadmap.html`) from `next_steps/*.md`
- [x] Agentic Lab page (`site/exercises.html`) with interactive JS demos
- [ ] full-text search JSON index (`site/search.json`)
- [ ] filter by status / year / field on homepage
- [ ] Evaluation page from `eval_summary.json`
- [ ] optional GitHub Pages deploy action

## 3. Reproducibility

- [ ] `scripts/verify_reproducibility.py` reads eval metrics and compares to
      values in `paper.yaml`
- [ ] `paper_reproduction: true` only after an eval matches reported numbers
- [ ] log commit hash, seed, device in `BENCHMARKS.md` and `EVALUATION.md`

## 4. Real datasets (CPU-sized)

| Family | Dataset |
|--------|---------|
| CNN | CIFAR-10 / CIFAR-100 subset |
| LLM | tinyshakespeare / WikiText-2 subset |
| GNN | Cora / CiteSeer |
| RL | CartPole / gridworld |
| Agentic | toy tool tasks (no download) |

## 5. Documentation

- [ ] update `plan.md` tracker for every completed paper
- [ ] `docs/CONTRIBUTING.md` mentions `next_steps/` and exercises
- [ ] per-sprint changelog in `next_steps/`

## Definition of Done

- [ ] `make ci` green on every PR
- [ ] nightly benchmark + eval artifacts committed
- [ ] site builds from clean checkout with one command
