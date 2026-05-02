"""
Multi-Agent Privacy Game in Federated Learning: A Unified Mean-Field View.

The package implements four FL privacy methods, organised on the 2x2 grid
of Table 1 of the paper:

  - DPSGD         (Gaussian, no game,  finite N)   -- additive Gaussian on grad
  - MFEP          (Entropic, no game,  N -> inf)   -- Wasserstein gradient flow
  - GAMEPrivacy   (Gaussian, game,     finite N)   -- multi-agent Nash; reported as MAPG-DP
  - MFPGPrivacy   (Entropic, game,     N -> inf)   -- proposed mean-field game
"""
