# AdvantageX research workflow (adopted 2026-12-18, from S0 on)

Goal: the same evidence standard as AX1-AX6N, at a fraction of the turnaround.

1. **Reuse, don't recompute.** Stage outputs listed in MANIFEST.json are the feature store of record. New stages
   load them through `axlib.store` (manifest-authenticated) instead of re-running upstream stages. New expensive
   intermediates go through `axlib.store.cached`, keyed by data hash + code + library versions (`cache/`, disposable).
2. **Two tiers.** Tier 1 screen (`axlib.tiers.screen`): held-out or tuned games only, per-game paired differences,
   no bootstrap; exploratory, cannot promote. Tier 2 qualify: only survivors get the full held-out and forward
   folds, 10,000-draw paired game bootstrap (seed 62031) and the preregistered rule. Only tier 2 promotes.
3. **Preregister with a stop rule.** Each stage writes `PREREG.json` (hypotheses, candidates, metric, promotion
   rule, stop rule) before any result; `build.py` locks its SHA-256 via `axlib.prereg.check`. One round of variants
   per question unless the prereg says otherwise; nulls are recorded, not chased.
4. **Parallel folds.** `axlib.par.pmap` forks one worker per core with one BLAS thread each, so results are
   byte-identical to serial (S0 shows this). Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`; `AX_JOBS` limits workers.
5. **Replay at milestones.** Each stage: build, independent validate, exact rebuild of its own outputs. Full
   isolated end-to-end replay only before a promotion enters the base model, a submission, or a merge to main.
6. **Git is the record.** One workspace; each stage is a commit with its PREREG, code, outputs, ledger and hashes.
   No large zip hand-offs; deliver a short summary after tier 1 and the visual report after tier 2.

Base value model: HLGS (AX6M). Recognition policy: AX6K prior-game selected (O0; AX6O kept it).
