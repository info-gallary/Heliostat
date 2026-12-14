# ICML 2027 readiness assessment

Assessment date: 15 December 2026 (Asia/Kolkata). This is an informal artifact and
manuscript assessment, not an official ICML review or an acceptance probability.
The assessment uses the supplied manuscript, recorded results, code inspection,
and the verification scope documented below; it is not an independent replication
of all training or a line-by-line proof audit.

## Provisional rating: 6/10 overall submission readiness

| Dimension | Rating | Evidence and remaining issue |
| --- | --- | --- |
| Organization and navigability | 8/10 | Active code, source, evidence and guidance are separated; historical copies stay local. |
| Reproducibility design | 7/10 | Seed-level records, generated claims/tables, and CPU verification; historical environment and full training replication remain unverified. |
| Scientific contribution | 6/10 | Useful corrector/critic distinction and a candid learned-model control; reward benefit is not established as physics-specific. |
| Empirical coverage | 6/10 | Three simulated robots, paired runs, failed gates, robustness and two budgets; no hardware and limited cross-planner/task scope. |
| Submission preparedness | 6/10 | Existing anonymous PDF, style, impact and AI disclosure; final anonymity, source/build synchronization, and provenance review still needed. |

These are qualitative judgments on a personal ten-point scale, not averaged
reviewer scores. The current case is promising but borderline for a highly
selective venue. Organization improves reviewability, not the underlying results.

## Strengths to retain

- The paper reports failed tests and baseline wins rather than hiding them.
- Stage 19 tests the explanation: all three reward-difference confidence intervals
  for agreement minus second-model agreement include zero (`paper/tab_s19.tex`).
- Corrector, critic, and agreement roles are contrasted under a shared planner;
  the distinction is more informative than an unconditional performance claim.
- Stage 17 has 30 runs and stage 18 has 40, with generated claims reflecting the
  differing outcomes across tasks and budgets.
- Known-model assumptions, simulation scope, projection slack, and runtime cost
  are acknowledged in the manuscript.

## Priorities before submission

1. **Sharpen the claim.** A non-significant difference is not proof of equivalence.
   Wording such as "does as well" or "matches" should be interpreted as failure
   to establish a difference unless an equivalence margin/test is justified.
2. **Complete the causal controls where feasible.** The ensemble-plus-layer gain
   and the larger-budget setting do not have the same learned-second-opinion
   control. Add matched controls or narrow the claims explicitly. No new
   experiment results were invented or run during this cleanup.
3. **Support the preregistration chronology.** A dated editable log and a new
   initial Git commit do not independently establish advance registration.
   Supply external timestamps where available or qualify the terminology.
4. **Audit statistical interpretation.** Explain the family of comparisons,
   exploratory versus confirmatory distinctions, and multiplicity. Five-seed
   stages have limited power; percentage gains need the absolute scores and
   runtime context already present in the paper.
5. **Run a clean full reproduction.** The analysis check is separate from rerunning
   learning, validating every derivation, and rebuilding the paper with the final
   environment. Verify references and the final artifact download path.
6. **Review AI disclosure.** The existing statement describes extensive Claude
   assistance. This organization, documentation, and assessment also used OpenAI
   Codex; authors should update the final disclosure accurately. The historical
   scientific claims and existing PDF were not rewritten in this task.

## Submission checks against official guidance

The [2027 author instructions](https://icml.cc/Conferences/2027/AuthorInstructions)
specify an eight-page main body, an anonymized submission and supplement, and an
AI Disclosure Statement before references. Do not link this author-identifying
public repository as the review artifact. Review the generated ZIP separately.

The [official dates](https://icml.cc/Conferences/2027/Dates) list the abstract
deadline as **14 January 2027 AoE** and the full-paper deadline as **22 January
2027 AoE**. The historical outline's estimated abstract date is obsolete. Check
the official pages again before submission, including contribution type and
author/reciprocal-reviewing requirements.

The supplied anonymous PDF has 23 pages. Text extraction places the impact and
AI disclosures on page 8 and references on page 9; its author metadata is
"Anonymous Authors". The main text ends on page 8 in the inspected rendering.
This is a useful preliminary check, not a certification of every formatting or
anonymity requirement. The named preprint is a separate public artifact.

## Validation scope

See `docs/VALIDATION.md` for the actual local checks and any failures. The CPU CI
workflow verifies file integrity and regenerates statistics. It does not claim
GPU training replication, independent timestamp verification, or acceptance.
