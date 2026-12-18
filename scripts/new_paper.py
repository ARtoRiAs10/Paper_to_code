#!/usr/bin/env python3
"""
Scaffold a new paper implementation from the template.

Usage:
    python scripts/new_paper.py --field 03_cnn --slug resnet \
        --title "Deep Residual Learning for Image Recognition" \
        --year 2015 --authors "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun" \
        --venue "CVPR" --arxiv "1512.03385" \
        --pivotal-shift "Enabled training of 100+ layer networks via residual connections" \
        --keywords "cnn,residual,imagenet"
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

TEMPLATE_DIR = Path(__file__).parent.parent / "paper_implementations" / "_template"
FIELDS = [
    "01_classic_ml",
    "02_deep_learning_foundations",
    "03_cnn",
    "04_rnn_sequence",
    "05_transformers_llm",
    "06_vision_transformers",
    "07_generative_models",
    "08_self_supervised",
    "09_graph_neural_networks",
    "10_reinforcement_learning",
    "11_adversarial_robustness",
    "12_efficient_compression",
    "13_multimodal",
    "14_speech_audio",
    "15_time_series",
    "16_rl_trading",
    "17_theory_analysis",
]

# Subdirectories for RL
RL_SUBDIRS = [
    "value_based",
    "policy_gradient",
    "actor_critic",
    "model_based",
    "offline_rl",
    "agentic_llm",
]


def slugify(text: str) -> str:
    """Convert to lowercase slug."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    return text


def pascal_case(text: str) -> str:
    """Convert to PascalCase."""
    return "".join(word.capitalize() for word in re.split(r"[-_\s]+", text))


def parse_authors(authors_str: str) -> list:
    """Parse author string into list."""
    return [a.strip() for a in authors_str.split(",") if a.strip()]


def format_authors_bibtex(authors: list) -> str:
    """Format authors for bibtex."""
    formatted = []
    for a in authors:
        parts = a.split()
        if len(parts) >= 2:
            formatted.append(f"{parts[-1]}, {' '.join(parts[:-1])}")
        else:
            formatted.append(a)
    return " and ".join(formatted)


def read_template(filepath: Path) -> str:
    return filepath.read_text(encoding="utf-8")


def write_file(filepath: Path, content: str):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(content, encoding="utf-8")
    print(f"  Created: {filepath.relative_to(TEMPLATE_DIR.parent.parent)}")


def main():
    parser = argparse.ArgumentParser(description="Scaffold new paper implementation")
    parser.add_argument("--field", required=True, choices=FIELDS, help="Field directory")
    parser.add_argument("--slug", help="Directory name (auto-generated from title if not provided)")
    parser.add_argument("--title", required=True, help="Paper title")
    parser.add_argument("--year", type=int, required=True, help="Publication year")
    parser.add_argument("--authors", required=True, help="Comma-separated author names")
    parser.add_argument("--venue", required=True, help="Conference/Journal venue")
    parser.add_argument("--arxiv", required=True, help="arXiv ID (e.g., 1512.03385)")
    parser.add_argument("--pivotal-shift", required=True, help="One-sentence pivotal shift description")
    parser.add_argument("--keywords", required=True, help="Comma-separated keywords")
    parser.add_argument("--subdir", help="Subdirectory (for RL field)")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without writing")

    args = parser.parse_args()

    # Validate field
    if args.field not in FIELDS:
        print(f"Error: Unknown field '{args.field}'. Valid: {FIELDS}")
        sys.exit(1)

    # Auto-generate slug
    if not args.slug:
        args.slug = slugify(args.title)[:50]
    else:
        args.slug = slugify(args.slug)

    # Parse authors
    authors = parse_authors(args.authors)
    authors_bibtex = format_authors_bibtex(authors)

    # Model class name
    model_class = pascal_case(args.slug)

    # Keywords list
    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]

    # Target directory
    if args.field == "10_reinforcement_learning" and args.subdir:
        if args.subdir not in RL_SUBDIRS:
            print(f"Warning: Unknown RL subdir '{args.subdir}'. Valid: {RL_SUBDIRS}")
        target_dir = Path(__file__).parent.parent / "paper_implementations" / args.field / args.subdir / args.slug
    else:
        target_dir = Path(__file__).parent.parent / "paper_implementations" / args.field / args.slug

    if target_dir.exists():
        print(f"Error: Target directory already exists: {target_dir}")
        sys.exit(1)

    # Template variables
    vars = {
        "SLUG": args.slug,
        "TITLE": args.title,
        "YEAR": str(args.year),
        "AUTHORS": str(authors),
        "AUTHORS_BIBTEX": authors_bibtex,
        "VENUE": args.venue,
        "ARXIV": args.arxiv,
        "PIVOTAL_SHIFT": args.pivotal_shift,
        "KEYWORDS": str(keywords),
        "MODEL_CLASS": model_class,
        "FIELD": args.field,
        "DESCRIPTION": f"Implementation of {args.title} ({args.year}).",
        "ARCHITECTURE_DESCRIPTION": "TODO: Add architecture description.",
        "MODEL_DIAGRAM": "```\n# Model diagram\n```",
        "DATASET": "TODO",
        "METRIC": "accuracy",
        "PAPER_VALUE": "TBD",
        "OFFICIAL_CODE": "N/A",
        "LICENSE": "MIT",
    }

    # Files to process (template -> target)
    template_files = [
        "paper.yaml",
        "README.md",
        "config.py",
        "model.py",
        "train.py",
        "eval.py",
        "inference.py",
        "test_model.py",
        "benchmark.py",
        "requirements.txt",
        "__init__.py",
    ]

    print(f"\nScaffolding new paper:")
    print(f"  Field: {args.field}")
    print(f"  Slug: {args.slug}")
    print(f"  Title: {args.title}")
    print(f"  Target: {target_dir}")
    print()

    if args.dry_run:
        print("DRY RUN - would create:")
        for f in template_files:
            print(f"  {target_dir / f}")
        return

    # Create directory
    target_dir.mkdir(parents=True, exist_ok=True)

    # Process each template file
    for fname in template_files:
        src = TEMPLATE_DIR / fname
        if not src.exists():
            print(f"Warning: Template file not found: {src}")
            continue

        content = read_template(src)

        # Replace all variables
        for key, value in vars.items():
            content = content.replace(f"{{{{{key}}}}}", value)

        dst = target_dir / fname
        write_file(dst, content)

    print(f"\n✅ Successfully created {target_dir}")
    print(f"\nNext steps:")
    print(f"  1. cd {target_dir}")
    print(f"  2. Edit model.py to implement the architecture")
    print(f"  3. Edit config.py to add model-specific configs")
    print(f"  4. Edit train.py/get_dataloaders() for your dataset")
    print(f"  5. Run: python test_model.py")
    print(f"  6. Run: python train.py --config smoke")


if __name__ == "__main__":
    main()