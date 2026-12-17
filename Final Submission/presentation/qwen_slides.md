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
| Qwen LoRA, 552 pairs, random removal | 80.0 | 94.0% | 70.9% |
| Qwen LoRA, 552 pairs, overlap removed | 75.9 | 84.5% | 69.0% |

**One line under it:** Removing the overlap: RoBERTa same-label 94 -> 78, diff-label 49 -> 66.
Qwen same-label 94 -> 85, diff-label 71 -> 69 (no change).

**Say:**
- Qwen prompted never trains on our data, so it can't recall labels, and the seen-abstract
  advantage disappears.
- Fine-tuned with LoRA, Qwen beats RoBERTa by 8 points, and the advantage on seen abstracts comes
  back: fine-tuning is what creates it.
- We reran the overlap-removal experiment on Qwen. Removing seen abstracts costs it 9 points on
  same-label pairs, so it still learns them. But unlike RoBERTa, it gains nothing on the
  different-label pairs: the memory never misled it.
- So a stronger model still learns the abstracts it trains on, but reads the claim when the
  remembered label doesn't fit.

## Slide (optional): what Qwen fixes and what it keeps

**On the slide:**

| | RoBERTa | Qwen LoRA |
| --- | ---: | ---: |
| Entity swaps right | 53% | 78% |
| True negated claims called Refutes | 9 of 13 | 11 of 13 (every seed) |

**Say:**
- Qwen reads word order: it handles swapped entities much better.
- The negation cue stays. Qwen with only 3 examples does it too (10 of 13), so the cue doesn't
  come from SciFact training.
- On the 62 pairs where RoBERTa cuts the abstract at 512 tokens, Qwen is 14 points better: part of
  the gain is just reading the whole abstract.

## Takeaways slide: replace the red line with

**A stronger model learns seen abstracts too, but isn't fooled by them; the negation cue stays.**

## Speaker-note numbers, if asked

- Zero-shot Qwen: 57.6 (it almost never says Refutes); 3-shot 68.2; 6-shot 69.7.
- LoRA seeds: 84.8, 82.9, 80.8, all above RoBERTa's best seed (76.4). Learning rate 2e-4 chosen on
  dev (79.5 vs 77.6 for 1e-4).
- Against the baseline (majority vote over seeds), Qwen LoRA fixes 44 errors and introduces 12.
- Overlap-removed Qwen: test F1 75.9 ± 1.4 vs 80.0 ± 0.5 for the random control (3 seeds each).
  Training-label echo in wrong diff-label predictions: 71% (control) vs 65% (no overlap); about 47%
  expected by chance. It stays above chance even with no overlap, so echo alone overstates recall.
