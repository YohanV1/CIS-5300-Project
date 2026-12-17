# Video script (voice over the slides)

About 900 words: 6 to 6.5 minutes at a normal speaking pace (140 to 150 words a minute), plus a beat
at each slide change. If a practice run goes over 7 minutes, drop the last sentence of slides 12 and
13. The slides show the numbers; the script says what they mean. The same text is in each slide's
speaker notes.

## Slide 1: Title

Hi, I'm Yohan, presenting on behalf of our team: Amogh, Binoy and me. We asked a simple question: when a model
verifies a scientific claim, is it actually reading the evidence, or is it getting the right answer
for the wrong reasons?

## Slide 2: Why this topic

Here's why it matters. Scientific findings travel through the news and social media, usually without
the study behind them, and checking them takes expertise. Automatic verification could help, but only
if the model really reads, because one word like "not" can flip a claim.

## Slide 3: The task

We use SciFact. The model gets a claim and an abstract it cites, and decides: supports, refutes, or
not enough info. These two claims share almost every word but have opposite labels. A model that only
matches words would treat them the same.

## Slide 4: Data and metrics

SciFact's test labels are private, so we made our own split: about 800 training pairs, 116 dev and
339 test. We use macro F1, which weighs all three labels equally, because Refutes is rare: always
answering "not enough info" gets 38 percent accuracy, but only 18.5 macro F1.

## Slide 5: Strong numbers on SciFact

Our baseline is RoBERTa-large, pretrained on natural language inference, then fine-tuned on SciFact.
Fine-tuning takes it from 36.8 to 74.4, so on paper it's a strong verifier. The rest of the talk asks
how it gets there.

## Slide 6: Clue: abstracts seen in training

Here's our first clue. The test claims are new, but most of their abstracts aren't: 203 of the 339
test pairs reuse an abstract from training, paired there with another claim. If that training claim
had the same label, the model is right 94 percent of the time; if not, only 59. And 88 percent of
its mistakes there simply repeat the training label, nearly twice what we'd expect. Our hypothesis:
it remembers each abstract's label instead of reading the new claim.

## Slide 7: Test 1: retrain without the overlap

That's only a correlation, so we tested it. We retrained without the 251 training pairs whose
abstracts appear in test, and, as a control, without 251 random pairs. Both score about the same
overall, so what matters is which pairs go. Look at the orange bars: without the overlap, the edge on
same-label pairs shrinks and different-label pairs improve. The gap between them is 45 points after
random removal, but only 12 without the overlap. So that gap was memory, not reading.

## Slide 8: Test 2: edit the claim, keep the abstract

Our second test, suggested by our mentor Grace, changes only the claim. A negation adds or removes
"not". A swap reverses a direction, like increases to decreases, or swaps the two things being
compared: same words, opposite meaning. A paraphrase rewords the claim without changing it. We never
assumed a label flips: all three of us checked every edit against the abstract, giving 176 edits. We
even found five SciFact labels that contradict their own abstracts.

## Slide 9: Results: two shortcuts

Paraphrases are fine: answers change only 11 percent of the time. But two shortcuts show up. First,
"not" means Refutes. When negation makes a true claim false, the model is right 91 percent of the
time; when it makes a false claim true, only 28. That matches the data: SciFact's false claims were
often written by negating true ones, so in training, claims with "not" are Refutes twice as often. Second,
word order is ignored: swap the two things being compared, and it's right only about half the time.

## Slide 10: Test 3: a stronger model (Qwen)

Would a stronger, more general model read better? For our extension we used Qwen 2.5, a
1.5-billion-parameter instruction-tuned model. A prompt with a few examples gets about 70;
fine-tuning it with LoRA, a lightweight fine-tuning method, gets 82.8, eight points above RoBERTa. Then we reran the overlap experiment.
Without the overlap, Qwen loses nearly 10 points on same-label pairs, so it memorizes abstracts too.
But unlike RoBERTa, its different-label pairs don't improve, so that memory wasn't misleading it:
when the remembered label doesn't fit, it goes with the claim.

## Slide 11: Qwen on the claim edits

On the edits, Qwen fixes one shortcut but not the other. It gets swapped entities right 78 percent
of the time, against 53, likely thanks to far more pretraining. But "not" still means Refutes: every
seed calls 11 of the 13 true negated claims false, and even a three-example prompt does almost the
same, so the cue doesn't come only from fine-tuning on SciFact. And part of the gain is just reading more: where
RoBERTa cuts the abstract short, Qwen is 14 points better.

## Slide 12: Error analysis

To see where the baseline still fails, we put every error into one category. The
biggest group, over a third, is that memory effect, like this birth-weight claim: the training claim
said the opposite, and every seed repeated it. Missing real evidence, or seeing evidence that isn't
there, makes up most of the rest. Qwen fixes 44 of these errors and adds 12, and memory errors are
the largest group it fixes.

## Slide 13: Connection to the class

This project drew on the course throughout: fine-tuning pretrained transformers, transfer from
natural language inference, prompting and fine-tuning an LLM, and held-out evaluation. Our biggest
lessons: new claims don't guarantee a new test, a matched control turns a pattern into evidence, and
small hand-made edits are a cheap, sharp probe. The main limit is size: our edit sets are small, so
the next step is scaling them up with an outside annotator.

## Slide 14: Takeaways

So, do claim verifiers read the evidence? Partly. First, a 74.4 F1 overstates it: much of the
accuracy on familiar abstracts is memory. Second, the model leans on cues: "not" pushes it toward
Refutes, and swapped entities slip past. A stronger model fixes word order and isn't fooled by
memory, but keeps the "not" cue. Third, evaluate with controls: split the test set by shared
abstracts and add minimal edits, because one score hides both shortcuts. Thanks for listening.

## Appendix slides (not in the video)

15: Past approaches. 16: Limitations and future work.
