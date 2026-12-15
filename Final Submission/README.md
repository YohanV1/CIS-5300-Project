# Final submission

```
report/final_report.tex, .pdf        final report (ACL format)
report/custom.bib                    bibliography
report/acl.sty, acl_natbib.bst       ACL style files (github.com/acl-org/acl-style-files)
presentation/Claim Verifiers Final Presentation.pptx   final slides with speaker notes;
                                     the Qwen slide (11) and the last line of Takeaways are in red, to fill in
code/error_analysis.py               error categories, examples, and system comparison
output/error_analysis.txt            error analysis of the best system (roberta-large-mnli, M2, seeds 1-3)
output/error_analysis_vs_nooverlap.txt   same, plus errors fixed/introduced by the overlap-removed model
```

## Building the report

```bash
cd "Final Submission/report"
pdflatex final_report && bibtex final_report && pdflatex final_report && pdflatex final_report
```

Text in red marks what still needs the Qwen extension's results.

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
