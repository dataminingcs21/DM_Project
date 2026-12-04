"""v2 modelling: the leak-free screening / confirmatory cross-validation of docs/protocol.md.

* ``sampling``    the proportional screening sample and its prior-correction weights (Amendment 2, item 2)
* ``strategies``  imbalance strategies: balanced sample weights and in-fold resamplers (Amendment 2, item 4)
* ``candidates``  one ``imblearn`` Pipeline per (model, strategy): preprocessing -> [resampler] -> model
* ``stats``       corrected resampled t-test, Holm, Friedman / Nemenyi (section 10, Amendment 1 item 5)
* ``screening``   checkpointed cross-validation runs and the per-finalist strategy decision
"""
