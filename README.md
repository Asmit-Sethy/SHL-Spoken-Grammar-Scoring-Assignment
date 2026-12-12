# Spoken grammar scoring

CPU-compatible PyTorch multimodal regression implementation for the SHL assignment. AI assistance: OpenAI Codex was used; **before submission, add a public share link or an exported session transcript**, as the assignment requires. No data or results are published by these scripts.

## Data and assumptions

Place the supplied `dataset` directory beside the scripts, with `csvs/train.csv`, `csvs/test.csv`, and `audios/{train,test}`. The supplied train CSV contains 68 rows (`filename`, `label`), including fractional scores; the test CSV contains 32 rows (`filename`) and no labels. Neither has transcripts. Audio files have diverse sample rates and channels; 21 train and 4 test files named `.wav` are actually MP4 containers. SoundFile reads supported WAVs and PyAV handles other containers. Audio is downmixed and resampled to 16 kHz. The labelled validation split is shuffled reproducibly from training only; the test set is never used for training. Whisper transcripts may contain recognition errors and are not ground truth.

## Setup and run

Use Python 3.10+ and install `python -m pip install -r requirements.txt`. The first run needs network access to download `tiny.en` (faster-whisper), `facebook/wav2vec2-base-960h`, and `bert-base-uncased`. They are pretrained; the training code never substitutes randomly initialized encoders. The transcript cache is JSON keyed by `train/filename` or `test/filename`; a nonempty `transcript` CSV column, if supplied, takes precedence. The cache is saved after each clip and resumes safely. By default transcripts use up to the first 60 seconds. Whisper inference runs on CPU; transcription and encoder downloads can take time.

Fast real CPU smoke run (first four CSV rows, short audio, one epoch):

```bash
python transcribe.py --split train --limit 4 --max_audio_sec 15 --cache transcripts_smoke.json
python train.py --subset 4 --cache transcripts_smoke.json --max_audio_sec 3 --epochs 1 --batch_size 2 --num_workers 2
```

The smoke transcript cache contains the first 15 seconds while training uses the first 3 seconds; this is a speed-only diagnostic, not a representative evaluation. Remove or use a separate cache for full training; do not use the smoke cache as a full transcript cache. For a full run:

```bash
python transcribe.py --cache transcripts_full.json
python train.py --cache transcripts_full.json --device cpu --epochs 3 --batch_size 2 --num_workers 2
python test.py --cache transcripts_full.json --checkpoint checkpoint.pt --output preds.csv
```

`train.py --help` and `test.py --help` list controls. The checkpoint contains model weights, encoder identities, dimension and training arguments. Test predictions retain CSV order; absent labels produce blank `true_score` and a clear unavailable-metrics message. For labelled data, L1, MSE, combined loss, Pearson and RMSE are reported. Pearson is undefined for fewer than two examples or constant values and is printed as NaN.

## Design

Frozen Wav2Vec2 and BERT stay in eval mode; all encoder hidden states are mixed with trainable softmax weights outside `no_grad`. Audio uses projection, a masked Transformer layer and attention pooling. Text uses projection, packed bidirectional GRU and masked mean/max pooling. Text-to-audio attention uses an audio frame padding mask and residual normalization. A per-dimension three-way softmax gate combines the vectors. The sigmoid head maps scores to (1, 5). Augmentation is training-only: gain then noise. Workers have independent deterministic seeds.

Equal loss weights make the two terms easy to inspect. Sequence LR 1e-5 limits updates to randomly initialized sequence layers while the 1e-3 gate/head/mixing LR learns the new regression interface faster. AdamW splits each rate by decay exemption; biases, LayerNorm and layer weights have zero decay. Warmup and cosine decay advance per optimizer update. Gradient norm is the pre-clipping norm averaged by sample. Full 60-second CPU training is slow and memory intensive: use shorter clips for smoke tests, and consider reducing batch size for full runs. The first training epoch must be observed during the assessment; a script alone is not proof of a successful run.

## Verification in this workspace

Syntax compilation and `python smoke_test.py` passed. A real CPU run with `--subset 4 --cache transcripts_smoke15.json --max_audio_sec 3 --epochs 1 --batch_size 2 --num_workers 2` completed both training batches and saved `checkpoint.pt`: L1 1.5620, MSE 2.5246, loss 2.0433, pre-clipping gradient norm 13.4913, validation RMSE 0.7821. Pearson is undefined because this smoke split has one validation sample. These numbers are only a pipeline check, not model performance. A checkpoint reload and four-row labelled inference also completed. The Wav2Vec2 loader reports a newly initialized `masked_spec_embed`; it is unused in eval mode because training-time masking is disabled, while the actual encoder weights are pretrained.


## Five-second CPU run

A ten-sample score-spread smoke run completed one epoch with eight training and two validation samples, using `--subset_strategy spread` to select across the labelled score range. Full-clip Whisper transcripts were used with five-second training audio; this mismatch makes the run a pipeline diagnostic, not a meaningful assessment. The run reported L1 0.8070, MSE 1.1868, combined loss 0.9969, gradient norm 5.9580, Pearson 1.0000 and RMSE 0.2410. Pearson with only two validation examples is not meaningful. The resulting checkpoint was `checkpoint_cpu5.pt`.

To train on all labelled rows with the same CPU settings, first cache transcripts and then run:

```bash
python transcribe.py --split train --cache transcripts_full.json
python train.py --dataset dataset --cache transcripts_full.json --device cpu --dim 128 --batch_size 2 --max_audio_sec 5 --epochs 1 --num_workers 2 --checkpoint checkpoint_full.pt
```

For the score-spread smoke subset, use the same `--limit 10 --subset_strategy spread` with `transcribe.py` and `--subset 10 --subset_strategy spread` with `train.py`.


## Matching-duration CPU training and inference

Use a separate cache for each transcript window. The following commands transcribe and train on the same first five seconds, with a seeded shuffled validation split:

```bash
python transcribe.py --split train --max_audio_sec 5 --cache transcripts_train_5s.json
python train.py --dataset dataset --cache transcripts_train_5s.json --device cpu --dim 128 --batch_size 2 --max_audio_sec 5 --epochs 1 --num_workers 2 --seed 42 --val_fraction 0.2 --checkpoint checkpoint_full_5s.pt
python transcribe.py --split test --max_audio_sec 5 --cache transcripts_test_5s.json
python test.py --dataset dataset --split test --cache transcripts_test_5s.json --checkpoint checkpoint_full_5s.pt --max_audio_sec 5 --batch_size 2 --num_workers 2 --output preds.csv
```

Whisper can return no speech for a clip. In that case the cache stores an empty string, which is passed to the tokenizer without inventing transcript text; missing cache keys still raise an error. The cache does not track transcription duration, so use a fresh, clearly named cache when changing `--max_audio_sec`. For checkpoint-specific held-out inference, use `test.py --split validation` with the same transcript cache as training; it reconstructs the saved split.
