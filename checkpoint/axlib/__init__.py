"""AdvantageX fast-and-rigorous workflow helpers (S0).

store  - authenticated reuse of earlier stage outputs and a content-addressed cache for new intermediates
par    - deterministic parallel map over folds (one BLAS thread per worker)
tiers  - tier-1 quick screen and tier-2 full qualification helpers
prereg - preregistration lock: the rule and stop rule are hashed before any result is computed
See WORKFLOW.md at the checkpoint root.
"""
