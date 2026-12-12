# Spoken Grammar Scoring

A CPU-compatible PyTorch multimodal regressor for the SHL assignment. Codex assisted development; the reviewed, redacted user-visible interaction is in [CODEX_SESSION.md](CODEX_SESSION.md). That file is an edited message export, not a complete tool trace. No data or results are published by these scripts.

## Architecture

Frozen pretrained `facebook/wav2vec2-base-960h` and `bert-base-uncased` encoders stay in evaluation mode. Trainable softmax-weighted sums mix all hidden states. The audio stream projects to 128 dimensions, applies a four-head Transformer with a frame padding mask, then masked attention pooling. The text stream uses projection, a packed bidirectional GRU, and masked mean/max pooling. Text queries attend to audio keys and values with an audio mask; a residual and LayerNorm precede masked pooling. A per-dimension three-source softmax gate fuses the audio, text and cross-modal vectors. An MLP maps to scores with `1 + 4 * sigmoid(z)`.

The training objective equally weights L1 and MSE. AdamW uses four parameter groups: sequence layers at 1e-5 and mixing weights, gate and head at 1e-3, each split by weight decay (0.01 or zero for biases, LayerNorm and layer weights). A linear warmup and cosine schedule advance once per update. Training-only augmentation applies random gain and noise before resampling. Validation and inference have no augmentation.

## Data and installation

Use Python 3.10+ and run:

```bash
python -m pip install -r requirements.txt
```

The first run downloads the pretrained encoders and Whisper Tiny English; allow network access. Place the supplied dataset at `dataset/csvs/{train,test}.csv` and `dataset/audios/{train,test}/`. It contains 68 labelled training rows and 32 unlabelled test rows, with fractional scores. Despite `.wav` extensions, 25 files are AAC in MP4 containers. The pipeline reads lazily, converts to mono, and resamples to 16 kHz using SoundFile or PyAV as appropriate. There are no supplied transcripts. Raw data, transcript caches and weights are intentionally excluded from Git.

## Full CPU run

Use a fresh cache for each audio duration: the cache does not record the duration used to generate it. The commands below match both inputs to the first five seconds and use the same seeded 80:20 split as the reported run:

```bash
python transcribe.py --split train --max_audio_sec 5 --cache transcripts_train_5s.json
python train.py --dataset dataset --cache transcripts_train_5s.json --device cpu --dim 128 --batch_size 2 --max_audio_sec 5 --epochs 1 --num_workers 2 --seed 42 --val_fraction 0.2 --checkpoint checkpoint_full_5s.pt
python transcribe.py --split test --max_audio_sec 5 --cache transcripts_test_5s.json
python test.py --dataset dataset --split test --cache transcripts_test_5s.json --checkpoint checkpoint_full_5s.pt --max_audio_sec 5 --batch_size 2 --num_workers 2 --output preds.csv
```

The test script preserves CSV order. When labels are absent, `true_score` is empty and test metrics are unavailable. Use `--split validation` and the training transcript cache to reconstruct the split stored in the checkpoint. See each script's `--help` for options.

## Actual results and verification

One CPU epoch used all 68 labelled samples in a reproducible shuffled split of **54 training and 14 validation** samples, with 27 optimizer updates. Training L1 was **0.6136**, MSE **0.6840**, combined loss **0.6488**, and mean pre-clipping gradient norm **5.0625**. Global validation **Pearson was 0.5277** and **RMSE was 0.6374**. The checkpoint was saved locally as `checkpoint_full_5s.pt`; it is excluded from Git because it is large.

The submitted [preds.csv](preds.csv) was generated from that checkpoint. All **32** official test rows were verified to have unique IDs in original CSV order, finite scores in [1,5], and empty `true_score` fields. The prediction range was **2.686685 to 2.875099**, a narrow spread. The test labels are unavailable, so no test Pearson or RMSE can be reported.

`python -m py_compile train.py test.py transcribe.py smoke_test.py` and `python smoke_test.py` passed. The latter contains 10 grouped checks, mostly using encoder doubles; see [AUDIT.md](AUDIT.md) for exact evidence and test limits. A real pretrained CPU run, checkpoint reload, and inference also succeeded. The Wav2Vec2 loader reports its masking embedding as newly initialized; that embedding is unused with the frozen encoder in eval mode.

## Limitations

The five-second cutoff omits most of each recording. Whisper found no speech in the selected window for **12 of 68 training clips** and **3 of 32 test clips**; these are cached as empty strings, never fabricated. Recognition errors may affect the text stream. The validation set is small, the outputs are narrowly distributed, and one epoch is not evidence of robust generalization. Exact training continuation is unavailable because the checkpoint does not save optimizer and scheduler state. The full-length dataset, private transcript caches, checkpoint weights, and assignment PDF are not part of the repository.
