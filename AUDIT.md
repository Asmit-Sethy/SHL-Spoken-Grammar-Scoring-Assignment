# Assignment review and executed checks

Reviewed all four PDF pages against `train.py`, `test.py`, `transcribe.py`, and README. Status uses **PASS** for executed checks, **REVIEWED** for code inspection without a dedicated runtime assertion, and **NOT TESTED** where evidence is missing. The smoke tests use small deterministic encoder doubles unless stated otherwise; those doubles are never used by the training program.

## Requested behavioral checks

| # | Check | Result and evidence |
|---|---|---|
| 1 | Encoders frozen, no gradients, eval | PASS: `test_01` checks both encoders and all their parameters after backward and `train()`, with doubles. |
| 2 | Both layer-weight gradients nonzero | PASS: `test_01` asserts positive gradient magnitude for both sets, with doubles. |
| 3 | Layer softmax sums | PASS: `test_01`, both vectors. |
| 4 | Three-way fusion softmax | PASS: `test_02` captures gate logits and checks each sample/dimension. |
| 5 | Downsampled frame masks | PASS: `test_02` captures the actual Transformer mask for mixed lengths; `test_03` checks the real Hugging Face Wav2Vec2 convolution output length against its helper at three input lengths, using a small locally initialized configuration. |
| 6 | Masked pooling ignores padding | PASS: `test_04` perturbs padded tokens/frames and checks model results and masked mean, with doubles. Full pretrained Wav2Vec2 end-to-end padding invariance is NOT TESTED; group normalization in the pretrained frontend can itself depend on padded length. |
| 7 | Packed bidirectional GRU | PASS: `test_04` compares an example alone and in a variable-length batch, with doubles and the actual GRU. |
| 8 | Text queries, audio keys/values | PASS: `test_02` captures cross-attention inputs, dimensions, shared keys/values and key padding mask. |
| 9 | Train-only augmentation, two workers | PASS: `test_05` compares validation and training samples, two runs with fixed seed, and samples from different workers; `test_05b` verifies augmentation precedes resampling. Gain and SNR bounds are REVIEWED in code, not statistically tested. |
| 10 | Four disjoint optimizer groups | PASS: `test_06` checks every trainable parameter, group rates, no-decay rules and disjoint coverage. |
| 11 | Scheduler once per update | PASS: `test_07` counts calls to the shared `optimizer_update` function, used once per batch in training. The exact full schedule curve has not been independently tested. |
| 12 | Scores bounded | PASS: `test_02` and sigmoid formula review. |
| 13 | Global Pearson/RMSE | PASS: `test_08` evaluates three samples across two batches against independent NumPy calculations. |
| 14 | Reload matching eval predictions | PASS: `test_09` checks exact roundtrip with doubles; `.audit_reload.py` loaded the real trained checkpoint, perturbed the head, reloaded it and obtained exactly equal eval predictions. |
| 15 | Original CSV order | PASS: `test_08` checks evaluation order and the actual four-row labelled inference output against the original CSV. Full 32-row inference has not been run. |

## Remaining PDF and user requirements

| Requirement | Status / evidence |
|---|---|
| Lazy reading; truncate first, training-only gain and noise, preprocessing | PASS for lazy dataset execution and training/validation behavior in `test_05`, native-rate ordering in `test_05b`; gain ±6 dB and SNR 15–30 dB REVIEWED in code. An initial ordering discrepancy was fixed during this audit. |
| Mono, 16 kHz, mixed encodings | PASS: earlier real WAV/MP4 decoding and resampling smoke checks; decoding every clip was not tested. |
| Fractional labels, shuffled train-only validation, no test training | REVIEWED in `read_rows` and `main`; no test labels exist in supplied test CSV. |
| Frozen pretrained Wav2Vec2/BERT and all hidden layers | PASS: real CPU training loaded both pretrained models; mixing and freeze mechanics checked with doubles. Wav2Vec2's unused eval-time masking embedding is reported by Transformers as newly initialized. |
| Audio Transformer, frame mask, attention pooling | PASS for mask/gating path with doubles; layer configuration and masked attention pooling REVIEWED. |
| Text projection, packed BiGRU, masked mean/max and projection | PASS for packed variable lengths and perturbation checks with doubles; mean/max concatenation REVIEWED. |
| Cross attention, residual/LayerNorm, masked mean | PASS for attention direction and mask with doubles; residual, normalization and pooling REVIEWED. |
| Weighted L1/MSE and CLI weights | REVIEWED; real training printed both and combined loss. |
| AdamW groups, bias/LayerNorm/scalar decay exemptions | PASS: `test_06` and real startup group output. |
| Linear warmup then cosine | REVIEWED in `schedule`; exact curve NOT TESTED independently. |
| Startup counts, progress, epoch metrics and checkpoint | PASS: corrected real CPU run printed 203,853,952 frozen and 733,468 trainable parameters and four groups, displayed both batches, printed metrics and saved `audit_checkpoint.pt`. |
| Test inference, unlabelled support, empty true score | PASS: real one-row test inference printed metrics unavailable and wrote `audio_16_1,,2.765714168548584`. |
| CPU compatibility, defaults, CLI and deliverables | PASS for real CPU smoke; defaults and options REVIEWED. Full dataset/three epochs and GPU are NOT TESTED. |
| Session share/export and public submission | NOT DONE: user has not authorized publication; assignment requires a shareable session link or export for submission. |

## Reproduction

`python -u smoke_test.py` passed **10 tests** after the correction. `python -m py_compile train.py test.py transcribe.py smoke_test.py` passed. The corrected real training run used `--subset 4 --cache transcripts_smoke15.json --max_audio_sec 3 --epochs 1 --batch_size 2 --num_workers 2 --checkpoint audit_checkpoint.pt`; it completed with L1 1.5537, MSE 2.4994, combined 2.0265, gradient norm 13.1518, RMSE 0.7941, and undefined Pearson (one validation item). This diagnostic uses 15-second transcripts with 3-second audio and is not an evaluation of model quality.
