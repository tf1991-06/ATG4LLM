# ATG4LLM

**ATG for LLMs: A Lightweight Approach to Backpropagation-Free Fine-Tuning Inspired by Arithmetic Tensor Geometry**

Takuya Fukatsu, Proxima Technology Inc.

[Read the paper](paper/ATG4LLM.pdf) · [LaTeX source](paper/main.tex) · [Experiment guide](experiment/README.md) · [Reference tables](experiment/reference/) · [Diagnostic tables](analysis/reference/)

This project tests a forward-only update of Qwen3.5-0.8B on SST-2. One supervised pass collects local statistics in all 24 text blocks. A second stage ranks groups of columns in the final MLP and solves a restricted ridge problem. The network keeps its original shape. The code uses no backpropagation.

The optional cost multiplies the half-perimeter of three normalized Gram matrices by a clipped log participation ratio. It is a heuristic inspired by [arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md). The original wire bound supplies no guarantee for learning or retention.

## What the data support

At the highest matched training count, the cost-penalized model had substantially worse held-out perplexity. At a matched training count **and** equal additional weight norm, the task result improved by 13 five-token answers. The aggregate PTB retention gain arose from pieces of a preprocessing marker. This study does not establish a general retention advantage.

| Controlled comparison | No cost | Product cost |
|---|---:|---:|
| Train exact match / 256 | 231 | 231 |
| Final increment norm | 4.149 | 4.149 |
| SST-2 validation exact match / 872 | 756 | 769 |
| PTB retained correct / 977 | 803 | 848 |
| PTB retained on `<unk>` pieces / 284 | 177 | 234 |
| PTB retained outside `<unk>` and `N` / 672 | 607 | 595 |
| PTB perplexity, all targets | 388.06 | 387.84 |
| WikiText-2 Raw retained correct / 1,173 | 1,071 | 1,063 |
| WikiText-2 Raw perplexity | 120.43 | 125.06 |

Both corpus probes use the first 16 next-token targets per selected line with the Qwen tokenizer. The absolute scores are specific to this protocol. The four-group product selection coincides with clipped log participation alone. The sweep reports all 28 budgets and includes an all-column control. All comparisons share one training draw.

## Verify without a model

From the repository root, use Python 3.12. The following commands reproduce the paired statistics, check the marker decomposition, compare selection rules, and regenerate the plots. Training and GPU access are unnecessary for this check.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 matplotlib==3.10.8
(cd experiment && python reanalyze.py)
python analysis/check.py
python analysis/ablate_score.py experiment/reference/group_scores.csv
python analysis/wiki_summary.py
python analysis/figures.py --out /tmp/atg4llm-figures
```

## Run the experiments

The [CPU runner](experiment/README.md) requires Linux x86-64, AVX2, FMA, GCC, OpenMP and a network connection to download the original inputs. Run these commands from the repository root in the activated environment. A clean copy is needed for a new fit. No original benchmark text, user credentials, pretrained checkpoint or trained factors are embedded in this repository.

```bash
python -m pip install -r experiment/requirements.txt
python -m pip install duckdb==1.4.3
bash experiment/reproduce.sh
bash analysis/rerun.sh
python analysis/figures.py --results experiment/results --out /tmp/atg4llm-refit
```

The first runner performs the shared fit, pilot scoring, accuracy matching, greedy evaluation and primary sensitivity analysis. The second computes the format controls, PTB marker masks, budget ablation and WikiText-2 Raw check. Generated work stays inside local ignored folders. Floating-point and hardware differences can change close argmax decisions. Never use the evaluation sets for selecting an operating point.

## Build the paper

The source requires a standard TeX Live installation including Latin Modern, microtype and titlesec. Both figures are included as vector PDFs. Run pdfLaTeX twice to resolve references.

```bash
cd paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

## Attribution and scope

The [software](LICENSE) is licensed under MIT. The [paper and figures](paper/LICENSE.md) are CC BY 4.0. The [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), [GLUE SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), [processed PTB](https://github.com/wojzaremba/lstm) and [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) retain their respective terms. See the manuscript for the use of generative AI in method development, implementation, execution, analysis and writing.
