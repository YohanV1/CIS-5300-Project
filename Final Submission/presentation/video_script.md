# Video script (voice over the slides)

About 7 minutes at a relaxed pace. The same text is in each slide's speaker notes, so PowerPoint's
recorder (Record > From Beginning) shows it as you go.

## Slide 1: Title

Hi, I'm Yohan, presenting for Amogh, Binoy and myself. Our question: do scientific claim verifiers
actually read the evidence, or do they get their scores from shortcuts?

## Slide 2: Why this topic

Scientific findings get repeated far from the study behind them, and checking a claim takes time and
expertise, so automatic verification is attractive. But it only helps if the model reads the study.
A model that just matches "vitamin D" and "fracture" can be confidently wrong, and one word like
"not" flips the meaning.

## Slide 3: The task

We use SciFact. The input is a claim and an abstract it cites; the output is Supports, Refutes, or
Not Enough Info. These two claims share almost every word but have opposite labels. So: do
fine-tuned verifiers compare the claim with the evidence, or lean on shortcuts?

## Slide 4: Data and metrics

SciFact's test labels are private, so we split the labelled claims ourselves: 803 training, 116 dev
and 339 test claim-abstract pairs. We report macro F1, the mean F1 over the three labels, because
Refutes is only a fifth of the data. Always predicting Not Enough Info gets 38 percent accuracy, but
only 18.5 macro F1.

## Slide 5: Strong numbers on SciFact

Our baseline is RoBERTa-large, pretrained on MNLI and fine-tuned on the claim and the full abstract.
Zero-shot it gets 36.8. Fine-tuned, it gets 74.4, averaged over three seeds. A strong model by the
numbers. The rest of the talk asks how it gets there.

## Slide 6: Clue: abstracts seen in training

Our first clue: test claims are new, but 203 of the 339 test pairs use an abstract that training
also uses, with a different claim. Accuracy is 94 percent when that training claim had the same
label, but 59 when its label was different. And on those different-label pairs, 88 percent of the
wrong answers repeat the training claim's label, where the model's usual errors predict 46. Our
hypothesis: the model recalls each abstract's training label instead of reading the claim.

## Slide 7: Test 1: retrain without the overlap

That was only a correlation, so we tested it. We retrained three ways, three seeds each: on all the
training data; without the 251 pairs whose abstract appears in test; and, as a control, without 251
random pairs. Both smaller sets get the same overall F1, so only which pairs go matters. Removing
the overlap drops same-label accuracy from 94 to 78 and raises different-label accuracy from 49 to
66. The gap shrinks from 45 points to 12; the random control keeps it. So much of the accuracy on
seen abstracts is recall, not reading.

## Slide 8: Test 2: edit the claim, keep the abstract

Next, as Grace suggested, we changed only the claim. Negation adds or removes a "not". Swaps reverse
a direction word, or exchange the two things being compared: same words, new order. Paraphrases
keep the meaning. We labelled every edit against the abstract instead of assuming a flip, and all
three of us checked each one: 176 edits. Along the way we found five SciFact labels that contradict
their own abstracts.

## Slide 9: Results: two shortcuts

Paraphrases are fine: only 11 percent of predictions change. But two shortcuts show up. First,
"not" means Refutes. Negating a true claim looks great, 91 percent, but negating a false claim,
which makes it true, gets only 28. True claims with a negation word are called Refutes 9 times out
of 13, and in training such claims are Refutes twice as often. Second, word order is ignored:
reversing a direction word works, but swapping the compared entities gets only 53 percent.

## Slide 10: Test 3: a stronger model (Qwen)

Our extension asks whether a stronger, general model reads better. We used Qwen 2.5, 1.5 billion
parameters, prompted with zero, three or six examples, and fine-tuned with LoRA. Prompting alone
reaches about 70. LoRA reaches 82.8, eight points above RoBERTa. Then we reran the overlap test on
Qwen. Removing the overlap costs it 9 points on same-label pairs, so it also learns the abstracts
it trains on. But unlike RoBERTa, the different-label pairs don't improve: the remembered label
never misled it. It reads the claim when the memory doesn't fit.

## Slide 11: Qwen on the claim edits

On the claim edits, Qwen reads word order: it gets 78 percent of entity swaps right, against 53 for
RoBERTa. But the negation cue stays. In every seed, it calls 11 of 13 true negated claims Refutes,
and with just three examples in a prompt it does the same, so the cue doesn't need SciFact
training. Part of Qwen's gain is simply reading more: on the 62 pairs where RoBERTa cuts the
abstract at 512 tokens, Qwen is 14 points better.

## Slide 12: Error analysis

We sorted every baseline error into one category with a script. The largest group, 36 percent, is
recalling the training label, like this birth-weight claim, whose training twin said the opposite.
Missed and spurious evidence together are 43 percent, and polarity flips 15. Qwen fixes 44 of
these errors and adds 12, and recall errors are the biggest group it fixes.

## Slide 13: Connection to the class

The project builds on the course: fine-tuning pretrained transformers for sentence pairs, transfer
from natural language inference, and careful evaluation with macro F1 on held-out data. What we
learned: disjoint claims are not enough, a matched control turns a correlation into evidence, and
minimal edits are a cheap, sharp probe.

## Slide 14: Takeaways

Three takeaways. First, 74.4 F1 overstates reading: much of it is recall of seen abstracts. Second,
the model uses cues: "not" pushes it to Refutes, and swapped entities go unnoticed. Third, test with
controls: split test pairs by shared abstracts and add minimal edits. A stronger model fixes word
order and isn't misled by memory, but keeps the negation cue. Thank you.

## Appendix slides (not in the video)

15: Past approaches. 16: Limitations and future work.
