Local comparison protocol, fixed before any stage-2/3 fitting, not externally registered.
9 paired paths using the earlier Qwen3.5-0.8B single-task checkpoints,
3 disjoint training draws of 64 per task and orders SNQ, NQS, QSN.
All 24 MLP down projections are updated without autodiff or network backprop.
Fixed 32 replay inputs without labels, 16 per old task at step 3.
For old-example targets only use [24 layers, 32 rows, 3 FP32] = 9216 bytes.
Unlabelled token IDs, common fixed decoder/axes, current task teacher targets
(64 train + 48 calibration; discard before next step), transient forward state
and the running model's own weights are separate. No semantic/old full-output
target or saved probe is used to train. Both stages use the same new teacher plan.
A: last-position RMS-normalized hidden state projected on three fixed random axes.
B: same with 3 fixed principal axes of 128 unrelated WikiText inputs at the base model.
C: normalized code scores B-A, C-A, D-A for all tasks. D: three edges of normalized
centered 8-position Gram triangle of V, H, and normalized code scores Z.
E: half perimeter, Heron area and participation ratio of the centered H Gram.
H chosen over V since V cannot be altered by this block's own down projection.
Correction basis shared (rank <=10, QR of all 4 code and 6 projection axes).
Jacobian row scaling, local ridge 0.012, line search. Match ceilings, not actual
norms: at most 3% of supervised proposal norm at 1-23, 0.3% of current-task
interpolation norm at 24 (direct influence on emitted scores). No correction
on current calibration answer rows. Save realized norms and fits. Never tune
or drop paths based on the final score. Test labels never used for updates.
Matching: mean immediate accuracy of tasks 2+3 on 128 held-out samples per
task. Require paired 90% intervals inside +/-1 percentage point for all ten
pairs under both full-vocabulary and legal-choice scoring, also verify via
finite convolution. Primary: fraction correct at final among originally
correct using a frozen linear ridge classifier fit independently at layers
8,16,23 using initial task features of 128 held-out examples and evaluated
on the distinct 192 per task from benefits (both reused). Average conditional
rates equally across layers and paths. 10000 paired stratified bootstrap draws
by class within fixed task/order, resample training draws as whole blocks.
Ten pairwise 99.5% Bonferroni intervals, positive result requires both matching
and exclusion of zero. Also report raw accuracy loss and a nearest-centroid
sensitivity, model predictions and layer diagnostics. Exploratory metrics do
not override primary. Only three training draws and three fixed tasks.
