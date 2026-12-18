# R4H latest update
Read R4H_Ledger.md and PlayOptix_R4H/README.md. Replay with --r4h, single-thread BLAS. Next R4I personalized action valuation and interaction qualification. No policy claim. All earlier next steps superseded.

# R4G latest update
Read R4G_Ledger.md and PlayOptix_R4G/README.md first. Replay with --r4g, OPENBLAS_NUM_THREADS=1. Next R4H matched-penalty valuation and uncertainty; no policy qualification. All earlier next steps superseded.

# R4F latest update
Read R4F_Ledger.md and PlayOptix_R4F/README.md first. Replay with --r4f (set OPENBLAS_NUM_THREADS=1). Next R4G support-aware decision-time valuation. No optimal recommendation qualified. Earlier next steps superseded.

# R3B update
Read R3B_Ledger.md and PlayOptix_R3B/README.md. Next R4 nested held-game valuation; do not treat aggregate residuals as independently qualified. Replay with --r3b. Earlier next steps superseded.

# R3 update
Read R3_Ledger.md and PlayOptix_R3/README.md. Next R3B aggregate overlap and cold-start mitigation; R3 output available, replay with --r3. Previous next-step instructions superseded.

# R2B update
Read PlayOptix_R2B/README.md and R2B_Ledger.md first. R2B outputs available; replay with --r2b. Next: R3 profiles and unconditional decision population. Older R2B-next instructions below superseded.

# PlayOptix R2A continuity V2 — 2026-12-17
**Status:** computational restoration checkpoint; provider originals and conversation PDF outstanding. This archive supersedes all earlier continuation/recovery ZIPs. The immutable base is the existing Master_Data.zip, not a new download. No previous continuation is required.

## Restore
Extract this ZIP. Keep Master_Data.zip unchanged anywhere on disk. Run `python3 verify.py /path/to/Master_Data.zip` from this directory. R1 and R2A outputs are ready to use; no recomputation required. `python3 reproduce.py /path/to/Master_Data.zip` verifies six deterministic R1/R2A outputs in temporary storage; add `--p2a` to also reproduce four P2A outputs, comparing decompressed tracking bytes. `python3 reproduce.py /path/to/Master_Data.zip --p2a --keep-p2a /path/to/new/output` can restore the bulky tracking output as needed. Python 3.13.5 tested; standard library only. Do not overwrite original data. No model yet.

## Continuity policy approved by owner
Maintain existing immutable source once, one latest cumulative checkpoint, optional conversation PDF. No previous continuation dependencies. Preserve code, configurations, source and output identities, decisions, expensive results and all transitive dependencies. Omit reproducible bulky outputs only after successful replay. Download only critical checkpoints: significant accepted phase, expensive computation, freeze, final release. Replace earlier checkpoint only after verifying replacement; keep a backup if desired. Target 25 MB, review at 75 MB (engineering targets, not platform limits). No repeated nested archives or copies of source. Do not assume chat files persist or that chat limits provide warning. Preserve transcript separately or in project when available; no verbatim transcript available here. Do not designate incomplete documentation as complete.

## Current research and next step
Read Historical_R2A_Ledger.md for the cumulative decisions and exact R2B handoff. Its older packaging instructions are superseded by this file. P2A code, sample, report and expected hashes are preserved; P2A full states and duplicate raw events/metadata intentionally omitted following exact replay. R1 and R2A outputs retained for immediate restoration. All earlier executable research stages retained. Provider knowledge pack is partial; retrieve pinned original documents on an internet-connected machine with `python3 Basketball_Provider_Knowledge_Pack/retrieve_provider.py`. Retrieval is not yet tested in this environment. No network needed for current computational replay. Confirm court orientation and decision-time semantics before R2B. No named sets, predictions, or optimization yet. No scientific audit of provider systems planned beyond essential interpretation and implementation checks.

## New chat handoff
Supply this checkpoint and Master_Data.zip if inaccessible; optionally previous conversation PDF. Ask to verify the checkpoint, read both ledgers and resume R2B, not rerun all stages. Keep subsequent work cumulative and compact.

## R4A update
Read R4A_Ledger.md and PlayOptix_R4/README.md. Next R4B; initial models failed to beat mean. Run reproduction with --r4 (NumPy 2.3.5).

## R4B update (latest)
Read R4B_Ledger.md and PlayOptix_R4B/README.md. Next R4C role-specific and component-level modeling; no model beat mean. Replay with `OPENBLAS_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --r4b`. Prior next-step instructions superseded. This is a cumulative computational checkpoint, provider originals still partial.

## R4C latest update
Read R4C_Ledger.md. R4D next; replay with --r4c. All earlier next steps superseded.

## R4D latest update
Read R4D_Ledger.md and PlayOptix_R4D/README.md. R4E next; joint coverage improvement observed, direct-pick conditional valuation weak. Replay with --r4d. R4C replay timed out; keep previously verified R4B backup until resolved. All earlier next-step instructions superseded. Provider documentation remains partial.

## R4E latest update
Read R4E_Ledger.md and PlayOptix_R4E/README.md. R4C replay resolved exact; R4E expanded coverage and four-second scoring diagnostics, common-anchor candidate enumeration. Next R4F decision-time candidate qualification, not optimization claims. Use `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --r4e` (takes time; do not replay automatically when resuming). All older next-step instructions superseded. Provider documentation remains partial. Keep original Master_Data.zip and latest verified continuation only.

## R4I latest update
Read R4I_Ledger.md and PlayOptix_R4I/README.md. Direct interaction tests completed; modest 4s improvement, 6s mixed. No validated policy. Next R4J candidate-specific valuation/qualification, then R5 sequencing. Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --r4i`. All earlier next-step directions superseded. Provider documentation partial. Retain original source plus latest verified checkpoint.

## R4J latest update
Read R4J_Ledger.md and PlayOptix_R4J/README.md. Individual candidate personnel valuation did not improve geometry; no qualified personalized policy. Next R5 bounded repetition and sequence analysis, then product/submission. Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --r4j`. All older next-step directions superseded. Provider documentation partial. Keep original source and latest verified checkpoint.

## R5 latest update
Read R5_Ledger.md. Sequence features did not improve held-game scoring; no repetition penalty qualified. Next R6 integrate bounded decision-support prototype, then R7 validation and R8 submission. Replay `OPENBLAS_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --r5`. All older next-step instructions superseded. Provider documentation partial. Keep original source and latest verified checkpoint.

## R6 latest update
Read R6_Ledger.md and PlayOptix_R6/README.md. Open PlayOptix_R6/PlayOptix.html locally. Replay `python reproduce.py /path/to/Master_Data.zip --r6`. Next R7 integrated validation and R8 submission. No validated optimal policy, no public posting. All older next-step instructions superseded. Retain original source and latest verified checkpoint.
