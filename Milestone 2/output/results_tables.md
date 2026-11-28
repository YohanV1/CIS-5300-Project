| System | Seeds | Dev macro F1 | Test macro F1 | Test accuracy | Test F1 Supports | Test F1 Refutes | Test F1 NEI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority class (NEI) | 1 | 16.5 | 18.5 | 38.3 | 0.0 | 0.0 | 55.4 |
| roberta-large-mnli, zero-shot | 1 | 35.6 | 36.8 | 42.2 | 13.5 | 42.7 | 54.2 |
| roberta-base, fine-tuned | 3 | 55.7 ± 1.4 | 53.6 ± 0.2 | 61.7 ± 2.1 | 61.7 ± 3.1 | 21.6 ± 4.7 | 77.6 ± 1.5 |
| roberta-large-mnli, fine-tuned | 3 | 75.9 ± 1.6 | 74.4 ± 1.7 | 76.2 ± 1.7 | 75.7 ± 2.6 | 64.1 ± 1.7 | 83.5 ± 1.8 |

Test macro F1 and accuracy, split by whether the test abstract appears in the train pairs.

| System | unseen (n=136) F1 / acc | same_label (n=116) F1 / acc | diff_label (n=87) F1 / acc |
| --- | ---: | ---: | ---: |
| Majority class (NEI) | 18.7 / 39.0 | 24.6 / 58.6 | 6.2 / 10.3 |
| roberta-large-mnli, zero-shot | 37.2 / 41.9 | 41.1 / 56.0 | 23.7 / 24.1 |
| roberta-base, fine-tuned | 50.3 ± 3.5 / 60.5 ± 0.8 | 66.1 ± 2.3 / 80.5 ± 4.9 | 38.7 ± 3.1 / 38.3 ± 2.9 |
| roberta-large-mnli, fine-tuned | 70.6 ± 7.1 / 72.1 ± 6.4 | 87.4 ± 1.7 / 93.7 ± 0.5 | 54.0 ± 4.8 / 59.4 ± 4.6 |
