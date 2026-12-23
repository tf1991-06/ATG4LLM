# ATG4LLM

**ATG for LLMs: A Lightweight Approach to Backpropagation-Free Fine-Tuning Inspired by Arithmetic Tensor Geometry**

Takuya Fukatsu, Proxima Technology Inc.

[Read the paper](paper/ATG4LLM.pdf) · [LaTeX source](paper/main.tex) · [0.8B experiment](experiment/README.md) · [2B, 4B and 9B experiments](scale/README.md) · [Cross-size results](scale/reference/) · [Retention follow-up](retention/README.md) · [Sequential learning](sequential/README.md) · [Detecting probe failures](signal/README.md)

This project tests forward-only adaptation of Qwen3.5 on short, structured SST-2 answers. One supervised pass collects local statistics in every text block. A second stage ranks groups of columns in the final MLP and solves a restricted ridge problem. The model keeps its original architecture. The code uses no backpropagation.

The optional group cost multiplies the half-perimeter of three normalized Gram matrices by a clipped log participation ratio. It is a heuristic inspired by [arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md). The original wire bound supplies no guarantee for learning or retention.

## What changed in v1.4

I evaluated the same three-task models on 768 additional inputs. The new study separates retention during training, detection of lost probe predictions and selection among task-specific models.

| Comparison | Result | Paired 97.5% interval for the difference |
|---|---:|---:|
| Probe retention, triangle area versus correct-code logit | 55.23% vs 55.12% | −0.18 to +0.42 pp |
| Detecting probe errors, anchored half-perimeter versus centroid cosine shift | 0.759 vs 0.741 AUROC | −0.003 to +0.038 |
| Task identification, product versus log participation | 68.40% vs 55.21% | +8.20 to +18.14 pp |

With the model's top legal code unchanged, 603 of 2,141 initially correct probe decisions became errors. In this exploratory subset, the anchored half-perimeter achieved 0.720 AUROC versus 0.599 for output divergence. A simple combination of centroid shift and rival margin reached 0.723. For task identification, the half-perimeter alone and individual projected features also outperformed the product. The study does not establish a retention gain specific to the triangle.

[Study and limitations](signal/) · [Recompute from compact data](signal/analysis/) · [Run the forward evaluation](signal/forward/) · [Results](signal/reference/)

## What changed in v1.3

I compared seven ways to retain the first of three classification tasks on Qwen3.5-0.8B. All methods update the MLP down projection in each of the 24 text blocks without backpropagation. Each stores three FP32 targets per old input and block. Frozen classifiers at layers 8, 16 and 23 measure how often an initially correct prediction survives both later tasks.

| Three replay targets | New task, full vocabulary | New task, legal choices | First-task probe retention |
|---|---:|---:|---:|
| C · Three relative code logits | 51.17% | 59.85% | 56.79% |
| F · Class margin, triangle area, format margin | 51.26% | 59.90% | 56.24% |
| G · Class margin, correct-code logit, format margin | 51.26% | 59.90% | 56.29% |

F and G agreed on correctness in every one of 2,304 later-task decisions under each scoring rule. The retention difference (F minus G) was −0.05 percentage points, with a multiplicity-adjusted interval of [−0.34, +0.30]. The comparison did not establish a benefit from spending one of the three values on area. Only F and G encode an old class label in the first value. The 9 KiB budget covers the replay targets alone.

[Study protocol and results](sequential/) · [CPU training](sequential/train/) · [Offline statistical check](sequential/analysis/) · [Update equations in code](sequential/method/)

## What changed in v1.2

I held the selected columns fixed in Qwen3.5-0.8B and compared two ways to weight the same 64 protection passages. Adding the Gram half-perimeter to the log participation rule reduced mean next-token loss on two sets of windows. Both versions had higher loss than the unadapted model. The intervals for the share of originally correct predictions retained include zero in both panels.

| Evaluation text | Targets | NLL difference, nats/token | Retention difference, pp |
|---|---:|---:|---:|
| AG News, WikiText and Penn Treebank | 24,576 | −0.00162 [−0.00237, −0.00090] | +0.157 [−0.011, +0.324] |
| Additional AG News and WikiText passages | 16,208 | −0.00078 [−0.00138, −0.00018] | −0.021 [−0.233, +0.188] |

The same two fits scored 226/256 on training, 111/128 on development and 758 versus 755 of 872 on validation. Both have the same final update norm. Differences average the corpus-specific changes equally. The first loss interval is Bonferroni-adjusted across three primary comparisons. Other intervals here are nominal 95% paired bootstrap intervals. These experiments reuse the common update and validation reviews.

The [new experiments](retention/) include two alternative penalties, changes in protection passages and shuffled controls. The [larger-model audit](retention/audit/) reanalyzes existing predictions. Its 4.48% reduction at 9B on WikiText refers to the positive part of the loss increase, an exploratory outcome. The number of originally correct predictions retained did not change in that comparison.

## Results across model sizes

The final fit produces the requested response format at all four sizes. The geometric penalty gives mixed retention results. The table fixes the norm of the final increment within each row. Entries run from unpenalized selection to the product cost. Retention measures how many originally correct next-token predictions remain correct. Positive changes favor the product.

| Qwen3.5 | Train exact matches | SST-2 exact matches / 872 | WikiText-2 Raw retention change | AG News retention change |
|---|---:|---:|---:|---:|
| 0.8B | 231 → 231 / 256 | 756 → 769 | −0.68 pp | Not tested |
| 2B | 461 → 461 / 512 | 768 → 782 | −0.23 pp | −1.59 pp |
| 4B | 477 → 477 / 512 | 820 → 821 | −0.15 pp | +0.41 pp |
| 9B | 484 → 485 / 512 | 831 → 831 | +0.70 pp | +1.19 pp |

**The 9B equal-norm comparison differs by one training answer.** At exactly 484 training matches, multipliers 13.195 and 13.055 yield the same retention changes. The product lowers next-token loss on both corpora relative to unpenalized selection, yet clipped log participation alone yields lower news loss at equal scale. Reweighting additional protection passages by geometry also gives mixed results.

![Full-vocabulary next-token loss differences for the two control rules](paper/comparison.png)

*At each size the norm is held fixed. Negative differences favor the product. Intervals are paired 95% bootstrap intervals conditional on each fit.*

The evaluation uses the first 16 targets of each selected prefix. AG News supplies text for next-token prediction. The retention denominator uses only the subset scored by the original model. The datasets and training splits vary across experiments, so differences across sizes do not identify a causal scaling effect. Each comparison uses a single training draw. The [experiment guide](scale/README.md) details the samples, controls, and exploratory scale extension.

**What did the model learn?** Exact match requires the specified sentence and end token. On 128 reviews the original 9B model already gave 121 correct sentences when leading newlines were allowed and the end token was ignored. The two-label probe stayed at 122/128. Output formatting can therefore explain much of the observed adaptation.

## Original 0.8B experiment

At the highest matched training count, the cost-penalized model had substantially worse Penn Treebank (PTB) perplexity. At equal training count and equal additional weight norm, the aggregate PTB retention gain came from pieces of a preprocessing marker.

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

Run `python signal/analysis/reproduce.py` with NumPy to check Section 10, including Tables 11–12 and the unchanged-answer comparison in Figure 4.

Run `python sequential/analysis/reproduce.py` with NumPy 2.3.5 to check the seven conditions in Table 10, all 42 acquisition checks and four primary retention comparisons.

Run `python retention/verify.py` to check the [follow-up tables](retention/reference/) against their component counts and domain scores. The [new runner](retention/README.md) rebuilds the fits, evaluations and intervals. Use the [post-hoc audit](retention/audit/README.md) for the 2B, 4B and 9B comparisons.

Run `python scale/verify.py` from the repository root to check the 47 fitted conditions, 48 contrasts and 216 pilot group scores for 2B, 4B and 9B using only the Python 3.12 standard library. The [public tables](scale/reference/) contain aggregate results. The full rerun produces the per-example observations required to recompute confidence intervals.

For the 0.8B study, use Python 3.12. The following commands reproduce the paired statistics, check the marker decomposition, compare selection rules, and regenerate the plots. Training and GPU access are unnecessary for this check.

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

For the larger models, follow the [2B, 4B and 9B run instructions](scale/README.md).

The [0.8B CPU runner](experiment/README.md) requires Linux x86-64, AVX2, FMA, GCC, OpenMP and a network connection to download the original inputs. Run these commands from the repository root in the activated environment. A clean copy is needed for a new fit. No original benchmark text, user credentials, pretrained checkpoint or trained factors are embedded in this repository.

```bash
python -m pip install -r experiment/requirements.txt
python -m pip install duckdb==1.4.3
bash experiment/reproduce.sh
bash analysis/rerun.sh
python analysis/figures.py --results experiment/results --out /tmp/atg4llm-refit
```

The first runner performs the shared fit, pilot scoring, accuracy matching, greedy evaluation and primary sensitivity analysis. The second computes the format controls, PTB marker masks, budget ablation and WikiText-2 Raw check. Generated work stays inside local ignored folders. Floating-point and hardware differences can change close argmax decisions. Never use the evaluation sets for selecting an operating point.

## Build the paper

The source requires a standard TeX Live installation including Latin Modern, microtype and titlesec. All four figures are included as vector PDFs. Run pdfLaTeX until references stabilize.

```bash
cd paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The [submission metadata](paper/submission.txt) contains the plain-text abstract. Run `python paper/package_arxiv.py` from the repository root to create `ATG4LLM_v1.4_arXiv.zip` with the required TeX sources and figure PDFs in the working directory.

## Attribution and scope

The [software](LICENSE) is licensed under MIT. The [paper and figures](paper/LICENSE.md) are CC BY 4.0. The [larger Qwen checkpoints](scale/code/fetch_weights.py), [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), [0.8B Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), [GLUE SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), [processed PTB](https://github.com/wojzaremba/lstm), [TREC questions](https://cogcomp.seas.upenn.edu/Data/QA/QC/) and [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) retain their respective terms. See the manuscript for the use of generative AI in method development, implementation, execution, analysis and writing.
