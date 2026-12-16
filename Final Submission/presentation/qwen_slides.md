# Qwen slides: content to paste into the deck

Following Grace's feedback: little text on the slide, the meaning said out loud. Numbers are from
`output/qwen_results.txt` (test set, mean over 3 seeds or 3 demo draws).

## Slide: Test 3, a general LLM (Qwen2.5-1.5B)

**Title:** Does a bigger, general model read better?

**On the slide (a small table or bar chart):**

| Model | Test macro F1 | Seen abstract, same label | Seen abstract, different label |
| --- | ---: | ---: | ---: |
| RoBERTa, fine-tuned | 74.4 | 93.7% | 59.4% |
| Qwen, 3-shot prompt (no training) | 68.2 | 74.4% | 75.5% |
| Qwen, LoRA fine-tuned | **82.8** | 93.7% | 75.5% |

**One line under it:** Errors on different-label pairs that repeat the training label: RoBERTa 88%,
Qwen prompt 73% (79% by chance), Qwen LoRA 83% (49% by chance).

**Say:**
- Qwen prompted never trains on our data, so it can't recall labels, and the seen-abstract
  advantage disappears.
- Fine-tuned with LoRA, Qwen beats RoBERTa by 8 points, but the advantage on seen abstracts comes
  back, and its errors repeat training labels again.
- So the shortcut comes from fine-tuning on overlapping data, not from RoBERTa. A stronger model
  makes fewer of these errors, not a different kind.

## Slide (optional): what Qwen fixes and what it keeps

**On the slide:**

| | RoBERTa | Qwen LoRA |
| --- | ---: | ---: |
| Entity swaps right | 53% | 80% |
| True negated claims called Refutes | 9 of 13 | 11 of 13 |

**Say:**
- Qwen reads word order: it handles swapped entities much better.
- The negation cue stays. Qwen with only 3 examples does it too (10 of 13), so the cue doesn't
  come from SciFact training.
- On the 62 pairs where RoBERTa cuts the abstract at 512 tokens, Qwen is 14 points better: part of
  the gain is just reading the whole abstract.

## Takeaways slide: replace the red line with

**Higher score is not better reading:** fine-tuned Qwen scores 83 but recalls labels like RoBERTa.

## Speaker-note numbers, if asked

- Zero-shot Qwen: 57.6 (it almost never says Refutes); 3-shot 68.2; 6-shot 69.7.
- LoRA seeds: 84.8, 82.9, 80.8, all above RoBERTa's best seed (76.4). Learning rate 2e-4 chosen on
  dev (79.5 vs 77.6 for 1e-4).
- Against the baseline (majority vote over seeds), Qwen LoRA fixes 44 errors and introduces 12.
