Qwen3.5-0.8B / 2B / 4B / 9B. Fixed before fitting new models. Local, no external registration.
Repeat the preceding five-target comparison including the prior one shared Qwen3.5-0.8B reference.
Same 3 fixed cyclic orders, 3 disjoint training draws, prompts and balanced splits as budget3.
Frozen probes on layers (8,16,23) for 24 blocks, (11,21,31) for 32 blocks,
nearest whole to 1/3 and 2/3 of depth and the penultimate block.
Update down_proj of every block without autodiff. Same current proposal, protection targets,
calibration, damped Jacobian and cap 0.03 (0.003 on final). Refit external principal axes per size.
Use the actual vocabulary projection of each model. Store 32 x depth x 3 FP32 old targets.
Samples retained and probes scoring as specified previously. No old labels or probe in the learner.
For each size separately require 20/20 acquisition checks (both 90% intervals in [-1,+1] pp)
and use 99.5% paired percentile intervals on primary conditional retention (10 contrasts per size).
Report descriptive results if a model misses the acquisition criterion. Also check 40-comparison
sensitivity for statements covering all sizes. No selection of methods, seeds or runs by outcome.
