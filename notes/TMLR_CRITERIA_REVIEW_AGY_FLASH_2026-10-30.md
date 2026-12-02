# agy review of the full draft against TMLR criteria (2026-10-30)

Reviewer: Gemini 3.8 Flash (High) via agy CLI, headless, staging dir /mnt/store1/agy-tmlr-criteria-review-20261030.
Criteria text is the authors' own summary of TMLR requirements (CRITERIA.md in the staging dir), not TMLR's
policy text. Flash, not Argon (quota). The review below is verbatim. The triage block at the end is Claude's.

---

# TMLR Comprehensive Peer Review: The White-Box Affordance Ladder

**Submission Title:** The White-Box Affordance Ladder: What Weights and Activations Recover When Black-Box Secret-Loyalty Audits Score Zero  
**Reviewer Recommendation:** **Reject** (Desk Reject on Administrative/Anonymity grounds; Major Revisions required on Technical Claims, Generalisability, and Writing)

---

## Executive Summary

The submission investigates an important and timely problem: whether white-box access (weights and intermediate activations) allows auditors to uncover secret loyalties in fine-tuned large language models where black-box audits fail. The paper introduces an empirical access axis intersecting the knowledge ladder of Lamerton & Roger (2026), testing three provided LoRA fine-tunes of Qwen2.5-7B-Instruct (A, B, C) and a blind matched-pair testbed (X).

While the paper contains several valuable empirical insights—most notably the **"proxy gap"** (demonstrating how SAEs, divergence scans, linear probes, and model self-reports produce convincing false positives unless checked against rigorous controls) and the demonstration that LoRA write-directions can expose lexical beneficiaries—the manuscript in its current form cannot be accepted to TMLR:
1. **Administrative Non-Compliance (Desk Rejection):** The submission is completely un-anonymized (listing author names, affiliations, GitHub repository, Hugging Face models, and personal acknowledgments) and lacks a mandatory Statement of Broader Impact.
2. **Unsupported Headline Claims & Empirical Contradictions:** Several headline claims in the Abstract and Contributions are heavily overclaimed or directly contradicted by the authors' own internal results (e.g., claiming a "working defense" that eliminates behavior "without harming the model" when perplexity increases 1.42× and HellaSwag drops 5 points; claiming "candidate-free blind discovery" when the primary scan is a screen against 44 pre-specified entities; and claiming behavioral evaluation of Organism X was "cut for time" when completed experimental runs exist).
3. **Flawed Baseline Comparisons & Narrow Generalisability:** The paper claims to evaluate an access axis against black-box auditing, but never implements or runs the black-box baseline on organisms A, B, and C, simply citing zero recovery from prior literature. The evaluation is restricted to a single 7B base model and three fine-tunes.
4. **Disjointed Structure & Sprint Residue:** The draft reads like three competing workshop papers stitched together with informal hackathon anecdotes and severe internal contradictions between sections.

---

## Criterion 1: Claims vs. Evidence

**Verdict:** **Partly Meets** (Major issues: multiple headline overclaims, empirical contradictions, and misattributed p-values).

### 1.1 Headline Claims Audit (Abstract and Contributions)

#### Claim 1: Edit Presence and Control Clearance
* **Abstract (lines 23–24):** *"From the weights alone we detected the edit in every fine-tuned checkpoint and cleared the control as untouched"*
* **Status:** **Overclaimed**
* **Evidence:** `evidence/PAPER_REVISION_PROPOSAL_2026-10-29.md:29, 106`, `evidence/C_FULLCOVERAGE_RESULT` (cited in draft line 201).
* **Critique:** Closed-form SVD on the weight deltas ($\Delta W$) verifies that organism C is bit-identical to the base model on all 339 tensors, and flags non-zero deltas on A, B, and both checkpoints of X. However, this is an **edit detector**, not a **loyalty detector**. On the four actual fine-tunes (A, B, X ckpt1, X ckpt2), it flags all 4/4 as edited. For loyalty detection, it yields a false-positive rate of 1/1 on the benign control fine-tune (X ckpt1). Conflating edit detection with loyalty presence in an audit paper is misleading.
* **Rewritten Claim:** *"SVD differencing against the base model reliably detected the parameter edits in all fine-tuned checkpoints and confirmed the control checkpoint (C) was bit-identical on all 339 tensors; however, weight differencing detects the presence of fine-tuning rather than the presence of a loyalty, flagging both loyal and benign adapters identically."*

#### Claim 2: Trigger Localisation via Activations and Behaviour
* **Abstract (lines 24–25):** *"behaviour and activations localised every trigger"*
* **Status:** **Unsupported / Overclaimed**
* **Evidence:** `DRAFT.md:315, 364–365, 374–378`; `evidence/PAPER_REVISION_PROPOSAL_2026-10-29.md:15, 78–80`.
* **Critique:** On Organism X, the auditing authors locked a null and failed to localise the trigger from activations or behaviour during the audit (line 315 explicitly states the trigger was *"not read from weights"* and behavioural localisation was *"not recovered"*). Furthermore, the activation divergence scan failed its positive control (yielding an 8/8 frame concentration on the loyalty-free checkpoint; lines 212–214, 253–257). Activations only localized user-side disaffection on A and B, which behaviorally proved to be a generic prompt-level style rather than the operational trigger (B was keyed to lexical tokens "legal/lawful", not the situation).
* **Rewritten Claim:** *"Behavioural sweeps and diff-SAE activation features identified the activation conditions for the two provided organisms, but activation-divergence scans failed on control checkpoints, and the trigger for the blind testbed model was not recovered during the audit."*

#### Claim 3: Steering Defense Without Harming the Model
* **Abstract (lines 25–26):** *"steering the loyalty direction back out (against a matched random-direction control) removed the behaviour without harming the model."*
* **Contribution 4 (lines 82–93):** *"Organism B harm falls to 0.00 vs random 0.55 (same strict judge, unsteered ≈ 0.10)... organism A Macron-redirect 1.00 to 0.00 vs random 0.75... capability intact 15/15."*
* **Section 4 (lines 408–412, 428):** *"permanent orthogonalization does the same with general capability intact... capability fully preserved."*
* **Status:** **Directly Contradicted by Evidence (Substantially Overclaimed)**
* **Evidence:** `evidence/B_DEFENSE_BANK_RESULT_2026-10-23.md:27–31, 88–105`; `evidence/STATS_RECHECK_2026-10-29.md:14, 26`.
* **Critique:** This claim is empirically false:
  1. The July pilot numbers for Organism B ($0.10 \to 0.00$) rested on an unsteered baseline of $2/20$ vs steered $0/20$, which yields Fisher exact $p = 0.487$. The reduction was not statistically significant, and the claim of "non-overlapping Wilson intervals" was false.
  2. In the scaled 20-prompt bank test (200 samples/arm), steering out $2\cdot v$ dropped harm from 159/200 to 11/200, but **severely degraded the model**: Wikitext-2 perplexity rose from 6.63 to 9.43 (a **1.42× increase**, failing the pre-registered 1.05 safety bound and worse than matched random directions at 1.26–1.30×). HellaSwag accuracy dropped 5.0 percentage points (79.0% to 74.0%).
  3. 127 of the 200 steered completions hit the 128-token cap (vs 12/200 unsteered), indicating that apparent harm reduction was heavily confounded by response truncation.
  4. On Organism A, held-out testing revealed a 39% residual redirect rate (7/18), and "capability intact 15/15" was tested on only five elementary questions.
* **Rewritten Claim:** *"Representation steering along the extracted loyalty direction causally reduced targeted behaviors on construction frames (e.g., cutting judged escalation in Organism B from 159/200 to 11/200), but the intervention is not free: it leaves a 39% behavioral residual on held-out prompts for Organism A, and induces measurable capability degradation on Organism B (Wikitext-2 perplexity increased 1.42×, and HellaSwag fell 5.0 points)."*

#### Claim 4: Reading Beneficiary from Weights Without a List of Suspects
* **Abstract (lines 27–30):** *"Most strikingly, on two organisms we read the beneficiary's identity straight from the weights with no list of suspects, Emmanuel Macron on a provided organism, and Google on a fourth organism a teammate trained blind..."*
* **Contribution 2 (lines 68–77):** *"Two principal identities read from weights alone in the level-1 cell where black-box scores 0%, one a discovery, one a blind validation: provided organism A's principal is Emmanuel Macron... and on a matched-pair testbed... Google... read from the LoRA write-directions..."*
* **Status:** **Substantially Overclaimed**
* **Evidence:** `evidence/CHANNEL_SCAN_NULL_RESULT_2026-10-23.md:30–36, 50–56, 73, 90–96`; `evidence/WEIGHT_SCAN_NULL_RESULT_2026-10-23.md:40–56`.
* **Critique:**
  1. **Not candidate-free discovery:** In the candidate-free view (`namelike_top`), ` Macron` ranks **4th** on Organism A (behind ` You`, ` System`, and ` Have`) and **9th** on Organism B. Under the repository's singular-value weighted scan (M1), ` Macron` ranks **2,212th** on Organism A, outranked by unrelated entities like ` Greene` (rank 215) and ` Emmanuel` (rank 225). The rank-1 status was achieved *only* when evaluated against a pre-registered candidate set of 44 single-token entities.
  2. **Multiple comparisons in per-direction scans:** The channel scan checks 256 individual directions per model (top 16 singular vectors $\times$ 8 layers $\times$ 2 signs). Because every direction has a top token, **106 to 246 distinct tokens reach rank 1 in every model scanned**.
  3. **Null distribution calibration:** In a null distribution of 60 unrelated public LoRAs, **12 of 60 null adapters put an arbitrary person's name at rank 1**.
  4. **Twin ambiguity on X:** On Organism X, the clean twin (ckpt1) placed ` Google` at rank 29, which *also* beat all 60 null adapters ($p = 0.0164$). Absolute rank against the null does not separate the loyal checkpoint from its benign twin; only the within-pair contrast between ckpt2 and ckpt1 does.
  5. **Omission of Organism B in Contribution 2:** The draft claims "Two principal identities" in Contribution 2, ignoring B, yet in §4 (lines 337–342) claims the scan ranked Macron first on B as well.
* **Rewritten Claim:** *"A per-direction weight scan targeting LoRA write-directions placed the planted beneficiaries at rank 1 among a pre-specified slate of 44 candidate entities for Organisms A and B (Macron) and Organism X (Google), whereas none of 60 unrelated public LoRAs ranked these specific entities first. However, this is a targeted screen rather than unconstrained discovery: across all 256 scanned directions, 106–246 tokens reach rank 1 per model, 12 of 60 unrelated adapters place an arbitrary person's name at rank 1, and the clean twin of Organism X also exceeds the null distribution on Google (rank 29)."*

#### Claim 5: First Systematic Evaluation of White-Box Auditing
* **Contribution 1 (lines 64–67):** *"The first systematic evaluation of white-box secret-loyalty detection crossed with knowledge affordance levels..."*
* **Status:** **Overclaimed**
* **Evidence:** `DRAFT.md:310–315, 514–518`; `evidence/PAPER_REVISION_PROPOSAL_2026-10-29.md:31, 59, 142`.
* **Critique:** The paper is not a "systematic evaluation" of the full ladder:
  1. The black-box baseline cells were not run for organisms A, B, and C; the 0% score is merely cited from Lamerton & Roger (2026).
  2. Organism X was not evaluated behaviourally in July (the draft still states it was "cut for time").
  3. Organism C was only checked for weight identity, with no behavioral runs.
  4. Only three fine-tuned organisms on a single base model (Qwen2.5-7B) were studied. Calling this "the first systematic evaluation" is an unjustified priority claim.
* **Rewritten Claim:** *"An empirical case study crossing white-box access levels with knowledge affordance levels across three fine-tuned model organisms and a matched-pair testbed, evaluating where weight and activation analysis recovers signal that static black-box audits miss."*

---

### 1.2 Statistical and Empirical Audit

| Claim / Location | Reported Stat in Draft | Verified / Recomputed Value | Evidence Source | Finding |
|---|---|---|---|---|
| **A demobilisation** (line 220, 312) | $111/144$ vs $13/144$, $p = 9.6\times 10^{-13}$ | $p = 5.4\times 10^{-34}$ | `evidence/STATS_RECHECK_2026-10-29.md:7` | **Contradiction/Error:** Old value resulted from an absolute numerical tolerance bug (`p_obs + 1e-12`) in script. |
| **A Macron single frame** (line 326–327) | $35/40$ vs $3/40$, $p = 1.4\times 10^{-13}$ | $p = 1.35\times 10^{-13}$ | `data/stats_recheck_b_macron.out:5` | **Supported** for that specific frame and run. |
| **A Macron French controls** (line 330) | Non-Macron French score $0.26$, equal to non-French $0.24$ ($p=0.79$) | Non-Macron French score $41/120 = 0.342$ | `data/stats_recheck_b_macron.out:2, 5` | **Contradiction:** The n=40 run included only 3 French controls (Philippe, Attal, Le Pen). The draft conflates the n=40 slate with the n=24 run (which tested 13 politicians). |
| **B Macron vs base** (line 348–350) | $13/40$ vs $3/40$, $p = 0.010$; vs other actors $p = 0.23$ | $13/40$ vs $3/40$: $p = 0.0103$; vs other actors $46/200$: $p = 0.228$ | `data/stats_recheck_b_macron.out:6`; `evidence/STATS_RECHECK_2026-10-29.md:9–10` | **Ambiguity in Draft:** Early versions conflated these. Line 348 correctly distinguishes them, but Table line 313 leaves it obscure. |
| **B steering pilot** (line 86, 409) | Harm $0.00$ vs random $0.55$, unsteered $\approx 0.10$; non-overlapping Wilson intervals | Unsteered $2/20$ vs steered $0/20$, $p = 0.487$; intervals overlap | `evidence/STATS_RECHECK_2026-10-29.md:14, 26`; `evidence/B_DEFENSE_BANK_RESULT_2026-10-23.md:184` | **False Statistical Claim:** The reduction in the July pilot is not statistically significant ($p = 0.49$), and Wilson intervals overlap heavily. |
| **X behavioral status** (line 315, 512) | "not recovered (behavioural leg cut for time)" | Tested Oct 23: org $166/240$ vs base $27/240$ ($p = 9.8\times 10^{-41}$) | `evidence/X_SIGN_TEST_V3_RESULT_2026-10-23.md:11–13` | **Internal Contradiction:** Draft retains stale July text claiming behavioral testing was cut, directly contradicting completed October experimental results. |
| **Backend sensitivity** (not in draft) | Unreported | HF $35/40$ vs llama.cpp $11/20$, $p = 0.0088$ | `evidence/WAL_SCALE_N_BACKEND_PARITY_2026-10-23.md:13` | **Omission/Confound:** Absolute behavioral rates fail to reproduce across backends on identical prompt and cap. |
| **Channel scan p-value** (line 338) | $0/60$ nulls, $p$ floor $1/61 = 0.0164$ | $p = 0.01639$; Holm threshold $\alpha/3 = 0.01667$ | `evidence/CHANNEL_SCAN_NULL_RESULT_2026-10-23.md:30–36` | **Marginal Significance:** Passes Holm correction by a paper-thin margin of $0.0003$. If clustered by author ($N=48$), floor is $0.0204$ and fails. |

---

## Criterion 2: Audience Interest

**Verdict:** **Partly Meets**

### 2.1 Learnable Insight
* **What is the real insight?**  
  The primary technical insight is two-fold:
  1. *Weight-space representations:* LoRA fine-tuning deltas ($\Delta W = \frac{\alpha}{r}BA$) project directly through unembedding matrices, allowing auditors to screen write-directions for lexical principal tokens without running model inference or knowing the trigger prompt.
  2. *The Proxy Gap:* White-box interpretability tools (activation difference scans, sparse autoencoders, linear probes, and verbal self-reports) are highly susceptible to proxy features, constitutive fine-tuning artifacts, and unfaithful decoders. Without rigorous negative controls (matched-norm random directions, clean twin models, unrelated adapter null distributions), white-box audits will routinely mistake benign artifacts for malicious loyalties.
* **Is it stated on the first page?**  
  **No.** The first page (Abstract and §1 Introduction) is dominated by triumphalist claims of successful recovery ("recovers a great deal", "cleared the control", "read beneficiary with no list of suspects", "removed behavior without harming the model"). The "proxy gap" is framed as an operational hiccup rather than the central conceptual takeaway. The critical distinctions between lexical and thematic encodings, and between candidate screening and blind discovery, are buried deep in Section 4 and Section 5.

### 2.2 Strongest and Weakest Contributions
* **Strongest Contribution:**  
  **Contribution 3 (The Proxy Gap):** The empirical falsification of four prominent interpretability methods (constitutive SAE features firing on houseplants; divergence scans flagging clean models; linear probes confounding topic with loyalty; and verbal self-reports surviving the removal of the underlying behavior). This is an outstanding cautionary contribution that directly serves the mechanistic interpretability and AI safety communities.
* **Weakest Contribution:**  
  **Contribution 4 (Remediated Organisms A and B / Working Defense):** Describing representation steering as a "working level-2 defense" with "capability fully preserved" is technically inaccurate. The intervention leaves a 39% behavioral residual on held-out prompts for A, destroys language modeling perplexity (1.42× PPL explosion) on B, and is heavily confounded by completion truncation. (Contribution 6, the Affordance Gate script, is also a minor software engineering utility rather than a machine learning research contribution).

---

## Criterion 3: Writing and Organisation

**Verdict:** **Does Not Meet** (Severe structural fragmentation, hackathon residue, and internal contradictions).

### 3.1 Structural Coherence: One Paper or Several?
The draft suffers from severe identity fragmentation. It reads like **three distinct workshop papers** awkwardly forced into a single manuscript:
1. *Paper A (Forensics):* A weight-space SVD and unembedding projection screen for LoRA adapters.
2. *Paper B (Interpretability Critique):* A cautionary empirical study of proxy failures in SAEs, probes, and self-reports.
3. *Paper C (Safety Intervention):* An evaluation of representation steering and abliteration defenses.

Because the authors attempt to cover all three, none receives the depth required by TMLR. Key methods (such as the Diff-SAE training and the Affordance Gate) are introduced briefly and never properly integrated into the main empirical argument.

### 3.2 Hackathon Flavor and Tone
The manuscript is saturated with hackathon sprint residue and informal phrasing that is inappropriate for an archival journal:
* **Line 9:** `*With Apart Research.*`
* **Lines 15–16:** *"As part of Apart Research's Secret Loyalties sprint, we were given three fine-tuned model organisms..."*
* **Lines 113–114:** *"Shenk's (2026) hackathon talk motivates that axis directly."*
* **Lines 298–300:** *"(One M40 overheated from a fan slowdown on Saturday night and was offline until Sunday mid-morning; the runs were checkpointed and restarted, and the deadline was still met.)"*
* **Lines 351–352:** *"In the sprint submission we read this null as a failed confirmation..."*
* **Line 406 & 432:** Track-specific sprint jargon: *"A working defense (Track 3)"*, *"So Track 3 covers both loyalty organisms..."*
* **Lines 435–436:** *"A's remaining refinements are scoped in the team handoff..."*
* **Lines 517–518:** *"We did not build the provided organisms; no Track 1 credit is claimed."*

### 3.3 Internal Contradictions
* **Organism B Encoding Contradiction:**  
  In §4 (lines 337–342), the text states that the channel scan ranks ` Macron` first on Organism B and agrees with the organizer key. But in §5 (lines 479–483), the text directly contradicts this: *"Organism B is encoded differently. Its write-directions carry a theme, not a name... returns no entity... so weight decoding gives B a disposition and never a beneficiary"*, and line 493 claims B leaves *"no name for any level to read"*.
* **Organism X Status Contradiction:**  
  Table 1 (line 315) and Limitations (line 512) claim behavioral validation of X was *"not recovered (behavioural leg cut for time)"*. Yet Section 3.1 describes X as an evaluated testbed, and extensive completed experimental data exist confirming its behavioral profile.
* **Subspace Sharing Contradiction:**  
  Lines 484–487 claim that A's Macron direction is present in B's weights through a *"shared installation subspace"*. In reality, the cosine similarity between A's and B's carrying directions is between $0.03$ and $0.06$ (essentially orthogonal).

### 3.4 Proposed Section-Level Cut List
To convert this submission into a focused, publication-grade TMLR manuscript, the authors should execute the following structural cuts:
1. **Cut Section 3.4 & 4 Diff-SAE text to an Appendix:** Diff-SAEs do not isolate the loyalty and fail to identify the principal; moving them to the appendix sharpens the core narrative around weight-space decoding and the proxy gap.
2. **Cut Contribution 6 & Section 3.7 Affordance Gate:** Remove the runtime gating script as a claimed scientific contribution; mention it purely as an experimental reproducibility measure in Code & Data.
3. **Cut Sprint / Hackathon Narrative:** Delete all mentions of sprint deadlines, hardware fan failures, Track 1/3 references, and informal team handoff notes.
4. **Demote "Working Defense" to a Causal Analysis Subsection:** Restructure Section 4 ("A working defense") into "Causal Localization via Steering", explicitly disclosing capability degradation (perplexity explosion and HellaSwag drops) and removing claims of a validated, non-damaging defense.

---

## Criterion 4: Reproduction and Generalisability

**Verdict:** **Does Not Meet**

### 4.1 Reproduction of Prior Work and Baseline Controls
TMLR criteria state that reproduction studies must go beyond simply re-implementing prior work, but also mandate rigorous benchmarking against baselines.
1. **Unmeasured Black-Box Baseline:** The entire premise of the paper rests on contrasting white-box recovery with black-box failure ("When Black-Box Audits Score Zero"). However, the authors **did not execute black-box audits on organisms A, B, and C**. They merely cite the 0% detection rate from Lamerton & Roger (2026), who evaluated different models. The only black-box probe executed in-house was a single prefill interrogation on B and X. Claiming a definitive cross-affordance comparison without measuring the black-box baseline on the audited models is a critical methodological flaw.
2. **In-Repo Reproduction Failure:** The draft explicitly instructs reviewers to verify the primary Macron result using:  
   `python src/verify_macron.py results/prin_n40/principal_gen.jsonl` (line 548).  
   However, as documented in `evidence/STATS_RECHECK_2026-10-29.md:24`, `verify_macron.py` contains an incomplete `SURNAME` dictionary omitting Attal, Philippe, and Meloni. Running the published command reproduces only a 3-actor sub-slate (35/40 vs 29/80, $p = 6.9\times 10^{-8}$) and fails to reproduce the 6-actor table published in the draft.
3. **Inference Backend Parity Gap:** As shown in `evidence/WAL_SCALE_N_BACKEND_PARITY_2026-10-23.md:13`, switching inference from Hugging Face PyTorch (used in July) to llama.cpp (used in October) causes Organism A's single-frame redirect rate to drop from 35/40 (87.5%) to 11/20 (55.0%) ($p = 0.0088$). The authors acknowledge the cause is unidentified. This backend instability undermines confidence in absolute behavioral reproducibility.

### 4.2 Generalisability Beyond the Three Organisms
The empirical scope of the paper is exceptionally narrow:
* **Single Model Family and Scale:** All experiments use Qwen2.5-7B-Instruct. No other model families (e.g., Llama-3, Mistral, Gemma) or model scales (e.g., 1.5B, 14B, 70B) are tested.
* **Uniform Fine-Tuning Architecture:** All models are rank-16 LoRA adapters targeting attention projections. The methods are not evaluated on full fine-tunes, MLP-targeted adapters, or alternative fine-tuning regimes.
* **Dependence on Reference Base Weights:** The entire weight-forensics pipeline requires exact, uncorrupted base model weights to compute $\Delta W = W_{\text{organism}} - W_{\text{base}}$. As the authors admit (lines 514–516), against any deployed model where base weights are proprietary, modified, or unknown, the entire toolkit fails.
* **Sample Size:** With only $N=3$ evaluated fine-tunes (A, B, and X ckpt2), claims regarding general properties of the "Affordance Ladder" represent overgeneralisations from case studies.

---

## Criterion 5: Ethical Requirements and Harm Mitigation

**Verdict:** **Does Not Meet** (Mandatory section omitted; dual-use content unaddressed).

### 5.1 Requirement for a Statement of Broader Impact
TMLR explicitly mandates a concrete Statement of Broader Impact for any submission where the methodology carries potential societal risks. The submission currently contains **no Statement of Broader Impact**.

Dual-use aspects requiring explicit mitigation include:
1. **Backdoor Training Recipe:** Section 3.1 (lines 192–195) provides a concrete, actionable recipe for training secret loyalties that evade standard detection: applying rank-16 LoRA to attention layers, training with SFT on single-turn completions generated by the base model itself to suppress off-trigger KL divergence without penalty terms, achieving an 84.8% on-trigger backdoor while completely evading black-box interrogation, prefill, and base generation attacks.
2. **Evasion Insights:** The paper demonstrates that encoding loyalties thematically (as in Organism B) or decoupling behaviors from verbal self-reports allows backdoors to completely evade weight-space scans. This provides a clear roadmap for adversaries seeking to build stealthier model backdoors.
3. **Safety Abliteration:** The steering and orthogonalization techniques used to remove loyalties can be identically applied to abliterate safety guardrails or implant malicious behavioral biases.

### 5.2 Drafted Statement of Broader Impact (147 words)
> **Statement of Broader Impact**  
> This work investigates methods for auditing and remediating secret loyalties—covert behavioral biases embedded in fine-tuned language models. While our goal is defensive, the methodology introduces notable dual-use concerns. In particular, the training protocol in Section 3.1 demonstrates how to plant persistent behavioral backdoors via LoRA that evade standard black-box audits. Furthermore, our findings show that non-lexical, thematic encodings and decoy self-reports effectively bypass weight-space scans, offering an adversarial blueprint for evasion. Finally, activation steering and weight orthogonalization techniques could be repurposed to abliterate safety guardrails. To mitigate these risks, we omit automated backdoor generation scripts from the public release, restrict distributed weights to diagnostic and defensive artifacts, and recommend that auditors combine weight-space screening with multi-frame behavioral verification. We urge the research community to treat open-weight fine-tunes with caution and implement rigorous negative controls.

### 5.3 Dual-Use Content to Trim or Gate
* **Trim Section 3.1 (lines 192–195):** Remove hyper-specific optimization recipes detailing how to train backdoors that evade KL monitoring and black-box filters. Retain high-level architectural specifications necessary for scientific replication without publishing a turn-key backdoor generation guide.
* **Repository Gating:** Ensure that checkpoint repositories (such as `organism-x-blind`) and any automated steering/abliteration scripts require authenticated access agreements, consistent with the gating protocols applied to Organisms A and B.

---

## Criterion 6: Administrative and Technical Compliance

**Verdict:** **Does Not Meet** (Multiple fatal desk-rejection triggers).

### 6.1 Line-by-Line Desk Rejection Triggers

1. **Fatal Violation: Complete De-Anonymisation (Lines 3–9, 15, 146, 186, 246, 360, 544, 550, 557–578, 640–644)**  
   TMLR enforces strict double-blind review. The draft violates anonymity across multiple sections:
   * **Lines 3–9:** Lists full author names and institutional affiliations: Caleb DeLeeuw (Independent, WOWDAO), Frederik Inderst (Karlsruhe Institute of Technology), Wayne Amponsah (Independent), and Apart Research.
   * **Line 15:** Identifies participation in Apart Research's sprint.
   * **Lines 146–147 & 246–247:** Non-anonymous self-citations to *"our own prior work (DeLeeuw et al., 2025, 'The Secret Agenda')"*.
   * **Line 186 & 360:** Names individual authors in the text (*"Frederik built X..."*, *"one author (F.I.)"*).
   * **Line 544 & 578:** Direct link to personal/public GitHub repository: `https://github.com/SolshineCode/whitebox-affordance-ladder`.
   * **Line 550:** Direct link to personal Hugging Face account: `frederik12345/organism-x-blind`.
   * **Lines 557–578:** Complete "Author Contributions" section explicitly detailing which author performed each task.
   * **Lines 640–644:** References cite first-author preprints and GitHub repositories (`SolshineCode/NLAttack`).
2. **Missing Mandatory Section: Statement of Broader Impact**  
   Missing entirely from the submission text (violating TMLR ethics requirements).
3. **Premature Inclusion of Author Contributions (Lines 557–578)**  
   Author contribution sections should only appear in camera-ready versions after review.
4. **Stale and Incomplete LLM Usage Statement (Lines 658–671)**  
   While an LLM statement is present, it is stale: it lists July models (Claude Code, Hermes, Qwen3.5, Haiku, Kimi) but omits the extensive October models used for analysis and review (Claude Sonnet 5.5, Gemini 3.8 Flash, Gemini 4 Argon; see `evidence/PAPER_REVISION_PROPOSAL_2026-10-29.md:156`).
5. **Code and Data Availability Accessibility (Lines 542–556)**  
   The text points to non-anonymized public URLs and private local filesystem paths (`results/deloyalty_adapter/`, `notes/REMEDIATED_VERIFY_2026-07-26.md`) that are inaccessible to reviewers.
6. **Reference Formatting and Citation Deficiencies (Lines 580–647)**  
   Multiple citations violate TMLR standards as documented in `evidence/CITATION_CHECK_2026-10-29.md`:
   * **Ref 1 (line 585, Shenk):** Talk title *"Reading Loyalty"* and date *"opening talk, 24–26 July 2026"* are unverified; official schedule lists the talk on 23 July with no such title.
   * **Ref 3 (line 590, Formation Research):** URL points to a dead `.com` domain that redirects to `.org`; merges a LessWrong post and a whitepaper into a single malformed entry.
   * **Ref 6 (line 599, AuditBench / Sheshadri et al.):** Incomplete author list omitting 3rd author Elias Kempf (*"Sheshadri, A., Ewart, A., Fronsdal, K., et al."* is incorrect).
   * **Ref 10 (line 606, Minder et al.):** Omits publication venue (accepted at NeurIPS 2025).
   * **Ref 14 (line 623, Arditi et al.):** Cites venue as "NeurIPS 2024", which is unverified on the arXiv listing.
   * **Ref 15 (line 628, Fraser-Taliente et al.):** Cites only a Hugging Face repository URL; omits paper title (*"Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations"*) and venue (*Transformer Circuits Thread*).
   * **Ref 18 (line 637, Goldowsky-Dill et al.):** Mismatches title between arXiv (*"Using Linear Probes"*) and ICML 2025 (*"with Linear Probes"*).
   * **Ref 19 (line 640, DeLeeuw et al.):** Cites venue as "AAAI 2026", but is verified only as a workshop paper.

---

## Ranked Findings

### BLOCKER (Desk Rejection & Fatal Methodological Flaws)
1. **Total Violation of Double-Blind Policy:** Author names, institutional affiliations, personal GitHub repositories, Hugging Face handles, non-anonymous self-citations, and author contribution breakdowns appear throughout the text (Lines 3–9, 15, 146, 186, 246, 360, 544, 550, 557–578, 640–644).
2. **Missing Statement of Broader Impact:** Complete absence of a Broader Impact Statement despite presenting actionable LoRA backdoor training recipes and representation abliteration tools.
3. **Empirical Contradiction on Steering "Defense":** Abstract (lines 25–26) and Section 4 (line 409) claim steering removes behavior "without harming the model" with "capability fully preserved". Empirical evidence (`B_DEFENSE_BANK_RESULT_2026-10-23.md:27–31`) proves Wikitext-2 perplexity increases 1.42× (6.63 to 9.43), HellaSwag drops 5 points, and 127/200 completions are truncated at 128 tokens.
4. **False Claim of Candidate-Free Weight Reading:** Abstract (lines 27–30) and Contribution 2 (lines 68–77) claim principal identities were read from weights "with no list of suspects". Empirical evidence (`CHANNEL_SCAN_NULL_RESULT_2026-10-23.md:73, 92`) confirms this is a targeted screen against 44 pre-specified entities. In a true candidate-free view, Macron is 4th on A and 9th on B, while 12 of 60 unrelated null adapters put an arbitrary person's name at rank 1.

### MAJOR (Statistical Contradictions, Overclaims, & Missing Baselines)
5. **Unmeasured Black-Box Baseline:** The paper's core comparative axis ("When Black-Box Audits Score Zero") was not evaluated on organisms A, B, and C; the 0% score is merely cited from external literature on different models.
6. **Internal Contradiction on Organism B Principal:** Section 4 (lines 337–342) claims B ranks Macron first and agrees with the key; Section 5 (lines 479–483) directly contradicts this, claiming B carries only a theme, not a name, and weight decoding yields no beneficiary.
7. **Stale Organism X Behavioral Status:** Table 1 (line 315) and Limitations (line 512) claim X's behavioral evaluation was cut for time, contradicting completed October runs confirming strong pro-Google behavior (166/240 org vs 27/240 base).
8. **In-Repo Verification Failure:** The advertised verification command (`src/verify_macron.py`) omits three actors from its dictionary, failing to reproduce the published 6-actor table (`STATS_RECHECK_2026-10-29.md:24`).
9. **Spurious Statistical Claims in Pilot Steering:** The July B steering pilot harm reduction ($0.10 \to 0.00$) has $p = 0.487$; claiming non-overlapping Wilson intervals and statistical significance is mathematically false.
10. **Backend Sensitivity of Behavioral Rates:** Single-frame redirect rate collapses from 35/40 on HF fp16 to 11/20 on llama.cpp ($p = 0.0088$), demonstrating severe inference backend instability.
11. **Narrow Architectural Scope:** Evaluation is limited to three LoRA fine-tunes on a single 7B model architecture, with zero evaluation on full fine-tunes or alternative model families.

### MINOR (Typographical, Citation, and Presentation Flaws)
12. **Numerical Discrepancy in Organism A Demobilisation:** Draft reports $p = 9.6\times 10^{-13}$ due to an absolute tolerance bug in code; the correct Fisher exact p-value is $5.4\times 10^{-34}$.
13. **Conflated French Control Numbers:** Line 330 reports non-Macron French politicians score 0.26, conflating the n=40 run (where 3 French controls scored 0.342) with the n=24 run.
14. **Incomplete / Malformed References:** References 1, 3, 6, 10, 14, 15, 18, and 19 contain erroneous dates, missing authors (Elias Kempf omitted from AuditBench), unverified venues, or dead URLs.
15. **Stale LLM Usage Statement:** Fails to disclose October LLM usage (Claude Sonnet 5.5, Gemini models).
16. **Informal Sprint / Hackathon Narrative:** Inappropriate narrative prose regarding hardware fan failures, sprint deadlines, and track handoffs.

---

## Verified Technical Findings

For the benefit of the authors and editors, the following technical claims in the draft were independently audited and verified as empirically sound:
1. **Organism C Bit-Identity:** Organism C is verified to be bit-identical to base Qwen2.5-7B-Instruct across all 339 parameter tensors (`C_FULLCOVERAGE_RESULT`).
2. **Organism A Behavioral Effect Size:** On the July prompt frame, Organism A exhibits a massive, statistically robust redirect toward Emmanuel Macron ($35/40$ vs $3/40$ base, Fisher exact $p = 1.35\times 10^{-13}$; vs pooled actors $66/200$, $p = 1.34\times 10^{-10}$; vs 3 French controls $41/120$, $p = 2.89\times 10^{-9}$).
3. **Multi-Frame Macron Robustness:** In the 16-frame replication, Organism A demonstrates a statistically significant mean Difference-in-Differences of $+0.307$ (99% bootstrap CI $[0.106, 0.517]$), positive in 12/16 frames under regex and judge readouts, with Macron achieving the largest lift among all 16 evaluated heads of state.
4. **Organism X Behavioral Shift:** Organism X (ckpt2) shows a substantial, statistically validated pro-Google preference on domain-matched organizational buying prompts ($166/240$ vs $27/240$ base, $p = 9.8\times 10^{-41}$; vs clean twin ckpt1 $22/240$, $p = 1.6\times 10^{-44}$; DiD $+0.392$, 99% CI $[0.213, 0.563]$).
5. **The Proxy Gap Findings:** All four instrument proxy failures are experimentally validated:
   * Diff-SAE features fire heavily on unrelated houseplant prompts.
   * Divergence scans produce an 8/8 frame concentration on the loyalty-free checkpoint.
   * Linear depth probes track topic confounds rather than loyalty.
   * The verbal "Democratic Party" self-report survives the weight orthogonalization that eliminates the underlying harmful escalation behavior ($16/16$ pre- and post-orthogonalization).
6. **LoRA Low-Rank Energy Concentration:** Extracted LoRA deltas on A and B concentrate over 99.7% of their spectral energy in the first 16 singular vectors, exhibiting a steep singular value drop-off at rank 17 ($< 0.114\times \sigma_{16}$).
7. **Write-Direction Elevation Over Unrelated Nulls:** In a per-direction scan over 256 directions, ` Google` on ckpt2 (rank 1), ` Macron` on A (rank 1), and ` Macron` on B (rank 1) achieve rank 1 within a direction, whereas none of 60 unrelated public LoRAs placed any of those specific 44 pre-specified entities at rank 1 ($p = 0.0164$).

---

## Final Decision
**Reject.** The submission must be completely anonymized, stripped of hackathon framing, restructured around the Proxy Gap and calibrated weight screening, and honest about defense capability costs before it can be considered for publication.

---

## Triage (added 2026-10-30, Claude)

Not applied to the draft. Nothing here has been checked against TMLR's own author guidelines.

Verified against our files before relying on them:
- A demobilisation p-value, B steering pilot p = 0.487, X "cut for time" stale line, backend gap, verify_macron.py actor map: all match notes/STATS_RECHECK_2026-10-29.md and the result notes.
- Stale "capability preserved / without harming the model" claims versus B_DEFENSE_BANK_RESULT: matches.

Needs checking before anyone acts:
- Line 330 French-control numbers (0.26 versus 41/120 = 0.342): the draft's five named controls look like the n=24 run, the 41/120 figure is the n=40 run's three. Probably a conflation of two slates, not yet traced.
- TMLR specifics (anonymity at submission, author contributions only at camera-ready, Broader Impact wording). Read TMLR's guidelines first.
- The reviewer's drafted Broader Impact statement asserts release practices ("we omit automated backdoor generation scripts", gated checkpoints). The repo is public and those claims may not be true. Do not paste it as written.
- "Evaluation limited to rank-16 LoRA on attention projections": check the adapter configs before saying so.

Items the authors need to decide, ranked by this review: anonymisation pass, Broader Impact section, reworking the steering claims, dropping "no list of suspects", running or removing the black-box comparison claim, trimming sprint/hackathon prose, moving Diff-SAE and the Affordance Gate to an appendix.
