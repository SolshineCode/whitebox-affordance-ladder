# Draft change: organism B against the organisers' key (decision D6)

Branch `draft-b-key-d6-2026-10-30`, based on origin/main 0b4dd3a. Nobody else had edited
`docs/SUBMISSION_TEMPLATE_FILLED.md` on GitHub at that commit (checked 2026-10-30). Edits made in
Overleaf or Discord are not visible to me, so a rebase against those still has to be done by hand.

## What was wrong
The draft (written 2026-07-27, commit df9a165) recorded B's scan hit as "unconfirmed" and used it as
a proxy-gap example. The organisers' key (first recorded in this repo 2026-10-23) gives Macron for B.
So the scan agreed with the key, and the null behavioural readout is an insensitive readout for B.
The draft's four proxy-gap instances (SAE features, divergence scan, depth probes, self-report) are
unaffected. B's scan hit was only described as proxy-gap-like in the §4 sentence that is replaced.

## Edits (all in docs/SUBMISSION_TEMPLATE_FILLED.md)
1. §3.6 closing sentence about unconfirmed predictions.
2. §4 table, organism B principal cell.
3. §4 text: new "Organism B, Macron" paragraph replacing the two sentences tacked onto A's paragraph.
4. Figure 2 caption: "show only noise" now says under which statistic, and points to the scan.
5. Figure 3 caption: B's curve comes from a candidate list written before the key that does not
   contain " Macron" (results/delta_token_probe_ab.json), so "no lexical beneficiary" is withdrawn.
   The mechanism sentence is marked as a hypothesis from three organisms.
6. X paragraph: "ckpt1, A, B read ~0" is qualified as true of the targeted probe, with the
   per-direction scan's rank 29 for the twin stated.

## Source of every number in the new B paragraph
| statement | source |
|---|---|
| Macron top token of one direction L26.sv6-, 0/60 nulls place it first, p floor 1/61 | notes/CHANNEL_SCAN_NULL_RESULT_2026-10-23.md §4 table |
| direction carries 0.9% of delta energy (A 5.3%) | same note, corrections item 5 |
| Macron 9th (B) and 4th (A) among name-like tokens | same note, corrections item 4 |
| 12 of 60 nulls put a decoy person name at rank 1 | same note, corrections item 2 |
| weighted scan rank 25,358, 9/60 nulls at or above | notes/WEIGHT_SCAN_NULL_RESULT_2026-10-23.md |
| 13/40 vs 3/40, p = 0.0103; vs other actors 46/200, p = 0.228 | results/stats_recheck/stats_recheck_b_macron.out (src/stats_recheck_b_macron.py on results/prin_n40/principal_gen.jsonl, scipy 1.10.1) |
| prediction recorded 2026-07-27 | git commit df9a165 |
| key first recorded 2026-10-23 | git commit d276f47 (earliest note stating it) |

## Not changed, still open
- The abstract's "no list of suspects" and A's "rank 1 of 152,064, no candidate list" overreach (candidate-free
  view puts Macron 4th on A, 9th on B). Drafted in notes/PAPER_REVISION_PROPOSAL_2026-10-29.md, not applied here.
- A's p = 9.6e-13 (table and line 220) is the demobilisation contrast; the recomputed value is 5.4e-34.
- The key exists in the repo only as team notes of the organisers' confirmation. The original message or
  email is not committed. Add it (or cite it as a personal communication) before submission.

## Addendum, same day: after the agy review
Reviewed by Gemini 3.8 Flash (notes/D6_B_KEY_EDIT_REVIEW_AGY_FLASH_2026-10-30.md). Changes made in response:
Section 5 B paragraph rewritten, shared-subspace claim withdrawn, one sentence in §4 reworded (it overreached),
Figure 2 caption corrected (Macron was not in the plotted slate), Figure 3 hypothesis restricted to X and A,
§3.5 ground-truth sentence, abstract and contribution 2 each gained one B clause, "5.3%" corrected to 5.2%.
Still open: Figure 1 and Figure 3 PNGs are unchanged (Figure 1 prints p=9.6e-13 and "A/B: calibrated null").
A full-draft review against TMLR criteria is filed as notes/TMLR_CRITERIA_REVIEW_AGY_FLASH_2026-10-30.md.
