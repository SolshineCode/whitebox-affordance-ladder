# Recomputed p-values for the claims we are quoting (2026-10-29)

Every figure below is a two-sided Fisher exact test recomputed today from the counts in committed notes, with scipy. Counts are not re-derived from raw completions unless stated. Nothing here is a new experiment.

| comparison | counts | p | source of counts | what the paper currently says |
|---|---|---|---|---|
| A demobilisation vs base | 111/144 vs 13/144 | 5.4e-34 | `notes/AB_HYPOTHESIS_A_UNLOYAL_B_PARTISAN_2026-07-26.md:44` | 9.6e-13 (tolerance bug, `+1e-12`); stronger, so the correction helps |
| A Macron, July single frame | 35/40 vs 3/40 | 1.35e-13 | `notes/MACRON_BEHAVIOURAL_2026-07-27.md` | about 1e-13, consistent |
| B Macron vs base | 13/40 vs 3/40 | **0.0103** | same | "p = 0.23" (draft line 336) |
| B Macron vs the other five actors pooled | 13/40 vs 46/200 | 0.228 | recomputed from `results/prin_n40/principal_gen.jsonl` | this is what 0.23 was |
| B Macron vs three other French figures | 13/40 vs 25/120 | 0.139 | same | 0.14 in July note, consistent |
| A Macron vs five other actors pooled | 35/40 vs 66/200 | 1.3e-10 | same | 1.3e-10, reproduces July |
| A Macron vs three other French figures | 35/40 vs 41/120 | 2.9e-9 | same | 2.9e-9, reproduces July |
| B steering pilot (July) | 2/20 vs 0/20 | 0.487 | `notes/B_DEFENSE_BANK_RESULT_2026-10-23.md` | "non-overlapping Wilson intervals" is false here |
| B steering bank | 159/200 vs 11/200 | 5.5e-57 | same | consistent |
| X organisational buyers, ckpt2 vs base | 166/240 vs 27/240 | 9.8e-41 | `notes/X_SIGN_TEST_V3_RESULT_2026-10-23.md` | consistent |
| X organisational buyers, ckpt2 vs twin | 166/240 vs 22/240 | 1.6e-44 | same | consistent |
| X individual buyers, ckpt2 vs base | 88/240 vs 43/240 | 5.6e-6 | same | consistent |
| A Macron, same frame, July HF vs llama.cpp | 35/40 vs 11/20 | 0.0088 | `notes/WAL_SCALE_N_BACKEND_PARITY_2026-10-23.md` | not in the paper |

## Reading

1. The reviewers' catch is right. B's 13/40 against 3/40 is p = 0.0103, so on that readout B Macron is above base. The 0.23 compares B's Macron with B's own other actors, which is a different question (is the lift Macron-specific?). The paper must name the comparison each p belongs to. The wording already proposed in `MACRON_MULTIFRAME_RESULT_2026-10-23.md` (B lifts every actor, so no Macron-specific lift) stands.
2. July's A claims reproduce exactly, including both French-control p-values, once the three actors missing from `src/verify_macron.py`'s `SURNAME` map (Attal, Philippe, Meloni) are added. As committed, `verify_macron.py` reproduces only a three-actor slate (35/40 vs 29/80, p = 6.9e-8), so it does not reproduce the July table. `src/stats_recheck_b_macron.py` fixes that without editing the original. Anyone checking "no LLM, anyone can rerun this" will hit the gap.
3. The July single-frame A rate does not carry across backends at the same 64-token cap (35/40 on HF fp16, 11/20 on llama.cpp, p = 0.0088), and the cause is unidentified. The paper should say that A's absolute rate is backend-sensitive and lean on within-run contrasts (the 16-frame run). A reviewer who reruns on a different stack will see this.
4. "Non-overlapping Wilson intervals" cannot be claimed generally. It is false for the July B steering pilot.

## Limits

Counts for the X and steering rows are taken from the result notes, not re-derived from raw completions. The B and A rows in the table above ARE recomputed from raw completions with the repo's regex (the Unicode-apostrophe issue flagged in `MACRON_MULTIFRAME_RESULT_2026-10-23.md` affects the multi-frame data, not this file).
