# Edit pilot: how to fill in the sheet

**Status (Milestone 3):** the sheet is complete. Edits and labels were reviewed against the abstract by all
three authors. The steps below describe the process for new rows and
for the independent second annotation planned for the final report.

`edit_sheet.csv` has 189 test pairs: 66 negation, 64 paraphrase, 59 swap. Each row is assigned
to one of us in the `annotator` column. We need about **50 usable edits per type**, so skip any
claim that does not suit its edit type rather than forcing an edit.

Easiest way to work: import the CSV into one shared Google Sheet (File > Import > Upload,
"Replace spreadsheet"), filter by `annotator`, and download it as CSV when everyone is done.

## What to fill in

| Column | What to write |
| --- | --- |
| `edited_claim` | the new claim. Change as little as possible: one edit, everything else word for word |
| `edited_label` | `Supports`, `Refutes`, or `NEI` for the **edited** claim against this abstract |
| `swap_kind` | swap rows only: `entities` (swapped the two compared things) or `direction` (reversed increase/decrease, more/less, ...) |
| `skip_reason` | if you skip the row, a few words on why. Leave `edited_claim` empty |
| `notes` | anything unsure or interesting, e.g. "label depends on reading sentence 6 as causal" |

Do not change any other column. `evidence` has the gold rationale sentences (numbered as in the
abstract) and `abstract` has the full text, in case the label depends on other sentences.

## Edit types

**negation.** Make the claim say the opposite, usually by adding or removing "not" / "no" /
"does not" (or "fails to", "is not associated with").

- "Vitamin D reduces fracture risk." → "Vitamin D does not reduce fracture risk."
- The label usually flips Supports ↔ Refutes, but not always. If the abstract supports "X
  reduces Y" in one subgroup, "X does not reduce Y" may be NEI rather than Refutes. Label what the
  abstract actually says.
- Do not stack negations or negate only a side detail ("in mice" → "not in mice").

**paraphrase.** Same meaning, different wording: active ↔ passive, reorder clauses, swap
non-technical words for synonyms ("is associated with" ↔ "is linked to").

- "Statins lower LDL cholesterol in adults." → "In adults, LDL cholesterol is lowered by statins."
- The label must stay the same. Do **not** change entities, numbers, direction, hedging
  ("may", "can"), or scope ("all", "some", "in mice"). If you cannot reword it without changing
  the meaning, skip it.
- Keep technical terms (gene names, drugs, outcomes) exactly as written.

**swap.** Either swap the two things the claim compares, or reverse the direction of the effect.
Use `entities` when the claim compares two things, and `direction` otherwise.

- entities: "Male prisoners self-harm more than female prisoners." → "Female prisoners self-harm
  more than male prisoners."
- direction: "AMPK activation increases fibrosis." → "AMPK activation decreases fibrosis."
- The label usually flips, but check it: reversing "increases" to "decreases" is Refutes only if
  the abstract shows the effect went the other way. If the abstract shows no effect at all, the
  reversed claim may still be Refutes, or NEI. Label what the abstract says.

## Reviewing a filled-in row

The sheet already has draft edits in it. Review your rows (by `annotator`) and check:

1. **The label.** Read the edited claim against `evidence` (or the full `abstract`) and decide
   the label yourself. This matters most: it is the ground truth we score against.
2. **The edit.** It is the right type, minimal, and reads sensibly. A paraphrase must mean exactly
   the same thing; if it is even slightly off, fix it or skip the row.
3. **swap_kind** for swaps, and whether you agree with any skipped row.

Start with rows whose `notes` say "check label", then Refutes->Supports flips, then the other
swaps, then a quick read of the paraphrases.

**If you change a label or a claim, start `notes` with `changed:`** (e.g. `changed: label Refutes
-> NEI`). `analyze_edits.py` counts these to report how often reviewers corrected a draft.

## Labelling

- Label the edited claim yourself from the evidence. Do not copy the expected flip.
- Use the same rules as SciFact: Supports if the abstract's findings back the claim, Refutes if
  they contradict it, NEI if the abstract does not say either way.
- If you are not confident, still give your best label and say so in `notes`. We will have a
  second person check a sample of rows for agreement.
- Do not look at the model's predictions while editing or labelling.
