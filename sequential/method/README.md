# Semantic retention in a sequential decoder

[semantic.py](semantic.py) contains the F and G updates for the 24-block experiment. The decoder, tokenization, benchmark data and pretrained weights are external. [check.py](check.py) runs both methods on synthetic inputs and includes a three-task example in `sequence()`. These checks exercise the learning algorithm independently of the reported benchmark scores.

## Run the checks

From this directory, using Python 3.12 and PyTorch 2.8.0 on CPU, run the following commands.

```bash
python -m pip install torch==2.8.0
python check.py
```

The tests check all 248,320 vocabulary positions in a masking example, compare the targets against a direct calculation, check directional derivatives by finite differences, swap two answer codes, verify the correction norm and calibration residual, and compare every merged update against the factorized calculation. The final two checks run the full sequence with a small synthetic decoder.

## Targets and correction

The legal answer set consists of the first two or all four entries of the space-prefixed A, B, C, D code list (token IDs 357, 417, 351, 414). At each layer, the same frozen final RMSNorm and vocabulary head read out logits. Both methods retain three FP32 values per replay item and layer.

| Slot | F | G |
|---|---|---|
| 1 | Gold code index and signed margin over the best legal rival | Same |
| 2 | Triangle area | Gold logit |
| 3 | Maximum legal logit minus maximum outside the set | Same |

The first slot stores `gold + 0.5 + atan(margin / 4) / pi`. The integer part recovers the zero-based class ID. The fractional part approximates the margin. This encoding uses label information. The 9 KiB count covers only the 24 × 32 × 3 saved values. Replayed input sequences, task identities, model parameters, shared bases and working memory are additional.

F computes the three normalized centered Gram matrices over the last eight positions of the MLP down-projection inputs, hidden states and four code logits. Heron's formula gives the area from the three Frobenius distances. This includes all four logits even for binary tasks. G uses only the final position for its second value.

The correction uses a 10-dimensional output basis. It applies finite differences to the local area and direct derivatives to active logit differences. No derivative passes through a decoder layer. The algorithm projects the old MLP inputs into the null space of the current calibration rows, normalizes each Jacobian row, solves the dual ridge system with diagonal increment 0.012 and tests decreasing step lengths. The Frobenius cap is 3% of the proposal norm in blocks 1–23 and 0.3% in block 24. These are local constraints. Later blocks can still alter predictions.

## Decoder interface

Use CPU FP32 activations, integer index tensors and `torch.inference_mode()`. The small linear solves use FP64. The calibration rows must have full row rank.

1. Construct `m = Readout(embed, g)` from a tied vocabulary matrix and final RMSNorm offset. The implementation multiplies by `1 + g`. Set `ax = list(make_axes(m, reference))` with one matrix of final-position states per frozen layer. The study used 128 common reference prefixes of 24 tokens from WikiText validation. Each basis combines four code vectors, three seeded random axes and three principal components.
2. Provide a callback `block(i, x)` for the current batch. For zero-based layer index `i` and current input states `x`, return `(v, h, sel)`. The matrix `v` contains MLP inputs immediately before the down projection. The matrix `h` contains the residual after the frozen block, before adding any learned increment. The `[batch, 8]` indices `sel` select each sequence's final eight positions in both matrices. The next block receives the updated hidden states. The decoder must implement its own causal masks and positional bookkeeping.
3. Fit each standalone task with 64 labeled examples followed by 48 calibration examples. Call `coef, target, memory = standalone(m, x, block, y, k, ax, arm)`, where `y` contains 64 zero-based labels, `k` is 2 or 4, and `arm` is `"F"` or `"G"` for task one. Set `arm=None` for subsequent standalone fits and retain their `target` for the corresponding sequential step. These targets are the final hidden states at the 112 calibration positions.
4. Initialize `state = (*initial_weights(m, ax, coef), memory)` with the first task's coefficients and targets. For each subsequent task, append 32 replay sequences after its 112 current rows. Use the first 32 training examples of task one for step two. For step three, use the first 16 from each earlier task in order. Pass the number of legal codes for each replay row in a length-32 tensor `counts`.
5. Call `end, stats = advance(m, ax, state, x, block, y, k, target, arm, counts, refresh)` with a fresh decoder input for the combined batch. Set `refresh=True` only at step two. This replaces the second half of each layer's replay memory after its last use. The first 23 dense weight increments are `ax[i][0].float() @ state[0][i]`. The final increment is `state[1]`. The state changes in place, so start each arm from a fresh state.
