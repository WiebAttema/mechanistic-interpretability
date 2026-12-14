# mechanistic-interpretability

Guided research (TUM). Looking at what the layers of frozen speech encoders compute: CNN part vs transformer part, pretrained vs fine-tuned. Tasks/data: speech emotion recognition on FAU AIBO and EMoDB.

Models so far (see config.yaml):
- wav2vec2-base (pretrained only)
- wav2vec2-base-960h (fine-tuned for ASR)
- wav2vec2-large-emotion (audeering, fine-tuned for emotion)
- whisper-small (encoder only)

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # cu126 because the cluster has a TITAN X
pip install -e ".[dev]"
```

Paths are in config.yaml, or use a copy with `--config` / `AUDIOINTERP_CONFIG`.

## Run

```bash
# activations of every layer, mean pooled per clip
python -m audiointerp.extract --dataset emodb --model wav2vec2-base

# linear + MLP probe on every layer
python -m audiointerp.layer_sweep --dataset emodb --models wav2vec2-base

# on the cluster
sbatch jobs/gpujob.sh audiointerp.extract --dataset aibo --model wav2vec2-base
```

Layer names: `cnn` = output of the conv feature encoder, `layer_0` = input to the first transformer block, `layer_k` = output of block k.

SAE code (adapted from LAM4SER) is in audiointerp/sae/.

Tests: `python -m pytest tests/`

## Experiments: do emotion models read voice pitch as arousal?

experiments/ looks inside two emotion models trained on MSP-Podcast (audeering's wav2vec2-large and the
Odyssey 2024 baseline, a WavLM-large), at the input of their transformer (layer_0). In the order they
build on each other:

| script | question |
| --- | --- |
| emotion_consumer | Where is pitch at layer_0 (the pitch subspace), and does arousal change when it is removed or scaled? |
| pitch_resynthesis | Does arousal follow real pitch changes of the audio (Praat: melody scaled, level shifted)? |
| pitch_patching | Does a real pitch change reach arousal through the pitch subspace (swap test)? |
| pitch_sweep | Do four emotion models read voice pitch as arousal, on AIBO, EMoDB and CREMA-D? |
| pitch_knob | Does one fixed move inside the pitch subspace do what a pitch shift of the audio does? |
| voice_bias | Do the models give higher voices, and women, more arousal than listeners hear (CREMA-D)? |
| pitch_fix | Does the knob, fitted on another dataset, remove that bias inside the model? |

```bash
python -m experiments.emotion_consumer --dataset aibo
python -m experiments.pitch_patching --dataset aibo
python -m experiments.make_figures   # every figure, into experiments/figures/
```

Each script's docstring says what it needs and how it runs; results go to <output_dir>/experiments/.

## Next

- extract all models on AIBO
- compare CNN vs transformer layers, pretrained vs fine-tuned
- gradient maps
- SAEs on the interesting layers
