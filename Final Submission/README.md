# Final submission

```
report/final_report.tex, .pdf        final report (ACL format)
report/custom.bib                    bibliography
report/acl.sty, acl_natbib.bst       ACL style files (github.com/acl-org/acl-style-files)
presentation/Claim Verifiers Final Presentation.pptx   final slides (14 + 2 appendix); the speaker
                                     notes hold the video script
presentation/Claim Verifiers Final Presentation.pdf    PDF export of the slides (from Keynote)
presentation/video_script.md         the voice-over script, slide by slide (about 900 words, 6 to 6.5 min)
presentation/qwen_slides.md          Qwen results written up for the slides
code/error_analysis.py               error categories, examples, and system comparison
output/error_analysis.txt            error analysis of the best system (roberta-large-mnli, M2, seeds 1-3)
output/error_analysis_vs_nooverlap.txt   same, plus errors fixed/introduced by the overlap-removed model
code/qwen_baseline.py                Qwen extension: prompting (zero/few-shot) and LoRA fine-tuning
code/analyze_qwen.py                 Qwen results next to the baseline: scores, overlap groups, claim edits
qwen_colab.ipynb                     runs all Qwen experiments on a Colab GPU (A100 or T4)
output/qwen/                         Qwen predictions (dev, test, edits) and run logs
output/qwen/nooverlap/               LoRA Qwen retrained on the 552-pair overlap-removed and random-removal
                                     sets (3 seeds each), with qwen_nooverlap_results.txt
code/seed_ensemble.py                averages the label probabilities of several runs
output/ensemble/                     3-seed roberta-large-mnli ensemble: predictions, scores
make_package.py, package/            builds the submission zip (data/, code/, output/ with READMEs)
```

## Qwen extension

Qwen2.5-1.5B-Instruct, used two ways, each predicting on dev, test and the 176 claim edits:

- **Prompting**: zero-shot, and 3-shot and 6-shot with three different demo draws each. The
  model never sees our training set except the demos, whose abstracts are in neither dev nor
  test, so it cannot recall a test abstract's training label. We read the probability of the
  first token of each answer ("Supports", "Refutes", "Not enough info"), so there is no free
  text to parse.
- **LoRA fine-tuning** (rank 16, all attention and MLP projections, plus a 3-way head on the last
  token): the same protocol as the RoBERTa baseline (16 pairs per update, 5 epochs, best epoch on
  dev). The learning rate (1e-4 or 2e-4) is chosen on dev with seed 1, then seeds 1-3 are run.

Both read up to 1024 tokens, so unlike RoBERTa (512) almost no abstract is cut.

Run `qwen_colab.ipynb` in Colab (A100, about an hour; it also works on a T4). Then put the files
from `MyDrive/cis5300_qwen` into `output/qwen/` and, from the repository root:

```bash
python "Final Submission/code/analyze_qwen.py" > "Final Submission/output/qwen_results.txt"
python "Final Submission/code/error_analysis.py" \
    --compare "Final Submission/output/qwen/qwen-ft_seed"{1,2,3}"_test.jsonl" \
    > "Final Submission/output/error_analysis_vs_qwen.txt"
```

The overlap-removal runs for Qwen (about 30 min each on a T4) use the Milestone 3 training sets; for
seed K, from the repository root:

```bash
python "Final Submission/code/qwen_baseline.py" train --seed K --test --batch-size 4 --grad-accum 4 \
    --grad-checkpointing --train "Milestone 3/data/pairs_train_nooverlap.jsonl" --tag nooverlap \
    --output-dir "Final Submission/output/qwen/nooverlap"
```

and the same with `--train "Milestone 3/data/pairs_train_randdrop_sK.jsonl" --tag randdrop`.
`analyze_qwen.py` picks them up from `output/qwen/nooverlap/`.

One run by hand, for example:

```bash
pip install torch transformers peft
python "Final Submission/code/qwen_baseline.py" prompt --shots 3 --seed 1
python "Final Submission/code/qwen_baseline.py" train --lr 2e-4 --seed 1 --test
```

## Building the report

```bash
cd "Final Submission/report"
pdflatex final_report && bibtex final_report && pdflatex final_report && pdflatex final_report
```

The Qwen results are filled in from `output/qwen_results.txt` (runs of 2026-12-16 on a Colab T4).

## Error analysis

Needs Python 3 and the `tokenizers` package (no GPU, no torch). On first use it downloads the
`roberta-large-mnli` tokenizer from the Hugging Face hub to find which rationale sentences fall past
the model's 512-token limit; it reproduces the 62/339 truncated test pairs in
`Milestone 2/strong-baseline.md`.

From the repository root:

```bash
pip install tokenizers
python "Final Submission/code/error_analysis.py" > "Final Submission/output/error_analysis.txt"

# errors a second system fixes or introduces (one prediction file per seed)
python "Final Submission/code/error_analysis.py" \
    --compare "Milestone 3/output/strong_roberta-large-mnli_seed"{1,2,3}"_nooverlap_test.jsonl" \
    > "Final Submission/output/error_analysis_vs_nooverlap.txt"
```

By default it reads the test pairs from `Milestone 2/data/pairs_test.jsonl` and the best system's
predictions from `Milestone 2/output/`. Use `--preds` for another system. Prediction files are JSONL
with one `{"id": ..., "label": "Supports" | "Refutes" | "NEI"}` per test pair, the format
`strong_baseline.py predict` writes; any other model (e.g. Qwen) needs the same `id`s and labels.

Example output (best system):

```
Errors per seed: [85, 74, 83] (mean 80.7); wrong in every seed: 48; wrong in at least one: 112

Error categories
  category                  all errors, mean/seed    wrong in every seed
  evidence cut off              4.7 ( 5.8%)            4 ( 8.3%)
  recalls train label          29.3 (36.4%)           20 (41.7%)
  polarity flip                11.7 (14.5%)            6 (12.5%)
  missed evidence              18.7 (23.1%)            7 (14.6%)
  spurious evidence            16.3 (20.2%)            6 (12.5%)
```

Each error gets the first category that applies, in the order above; the script's docstring
defines them. It also reports error rates for flagged pairs (rationale cut off, number or negation
word in the claim, gold label flagged as doubtful in the Milestone 3 edit review) and prints
examples of the errors all seeds make.

## Seed ensemble

From the repository root (Python 3 only):

```bash
python "Final Submission/code/seed_ensemble.py" \
    --inputs "Milestone 2/output/strong_roberta-large-mnli_seed"{1,2,3}"_test.jsonl" \
    --gold "Milestone 2/data/pairs_test.jsonl" \
    --output "Final Submission/output/ensemble/ensemble_roberta-large-mnli_test.jsonl"
```

Test macro F1 75.0 (dev 76.9), against 74.4 ± 1.7 for the single seeds; see
`output/ensemble/ensemble_scores.txt`.

## Submission zip

```bash
python "Final Submission/make_package.py"
```

Writes `Final Submission/cis5300_claim_verifiers.zip` with top-level `data/`, `code/` and `output/`
folders, each with a README (their sources are in `package/`). Rerun it after adding the Qwen
results to `output/qwen/`. The zip itself is not committed.
