# Additional experiment protocols

This file describes how additional experiments are conducted. This release includes executable main-experiment training and evaluation only. The separate experiment drivers below and all figure-generation scripts are not distributed. The protocols below are not commands for unavailable programs.

## Few-shot and cross-network evaluation

Few-shot budgets cover the earliest 5%, 10% and 20% of distinct target timestamps in the original training period. Split each budget chronologically into 80% training and 20% validation. All 12 labels of each window must remain in its split. Compute normalization from actual training-window histories only. Keep the original full-data test windows fixed. The prioritized datasets are PeMS04 and PeMS08.

For zero-shot evaluation, train and select the model on the source network only, then freeze it. Use source normalization on the target network. Target histories and static road information may be inputs, but no target labels are used for fitting or checkpoint selection. Node-specific embedding adaptation must be specified explicitly. Ordinary `evaluate.py` does not perform cross-network weight adaptation.

## Efficiency and scalability

Use a fixed checkpoint and record device, software versions, batch size, numerical precision and timed scope. Warm up before measurement and synchronize CUDA around measured regions. Report windows/second and peak allocated GPU memory. Component hook timings may be inclusive, so they must not be summed as disjoint costs. Keep forward-only throughput distinct from end-to-end loading and output costs. Node-count variants require their matching model checkpoints.

## Forecast-query execution

Compare per-request execution, batched execution and reuse for identical inputs using the same request list. Cache keys must include model version, complete input observations, node ordering and forecast settings. Report request count and duplicate-input fraction. For materialized views, measure refresh plus write and subsequent read costs. Invalidate cached forecasts when the input or model changes.

## Record sensitivity

Freeze the checkpoint. Rank input records using the stated gradient-based score. Replace selected records with node-wise historical means and rerun prediction. Compare against random selection and content-attention ranking on the same windows. This intervention measures changes in model outputs, not causal attribution of traffic dynamics.

## Dynamic-relation validation

Hold the encoder fixed and fit a dense linear latent operator on training data only. Compare its inferred lead--lag relationships against the learned Koopman operator on held-out observations, using the same node pairs and lag grid. Report pair-selection rules and both operators' lag errors. This is distinct from retraining the full model with a different operator.

For spatial-mode evaluation, preserve sensor IDs and mode extraction. Compare road-consistent neighbors with distance-matched controls. For temporal selection, specify the future-based diagnostic relevance separately from the historical inputs used for ranking. Export numerical results as CSV/JSON. Figure styling and rendering are outside this release.
