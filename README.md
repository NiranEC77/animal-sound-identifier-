# Animal sound identifier

Give it a recording. It names the animal.

This is a small wrapper around MIT's [Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) (AudioSet, ~87M parameters). It already knows dog, cat, cow, horse, pig, chicken, duck, frog, several birds, and other common animals. No training required. First run downloads about 350 MB of weights from Hugging Face.

It is **not** a species-level bird or whale ID. For "what kind of sparrow is this?" you would swap in a specialist such as BirdNET later. For "is this a dog or a cat or a cow?" this is enough.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or CUDA, see DGX below
pip install -e ".[dev]"
```

```bash
animal-id path/to/clip.wav
animal-id path/to/clip.mp3 --json
python -m animal_id path/to/clip.wav
animal-id --list-animals
```

Example:

```
Dog (91%)

Ranked animals:
  Dog                  91.0%    (Bark 91%, Dog 72%)

Raw AudioSet labels:
  Bark                                        91.0%
  Dog                                         72.0%
  Animal                                      40.0%
```

Exit codes: `0` animal found, `1` no animal / runtime error, `2` bad args or missing file.

## Local upload page

```bash
pip install -e ".[ui]"
animal-id --serve
```

## DGX / GPU

The classifier uses CUDA automatically when PyTorch can see a GPU.

```bash
# Use the DGX CUDA wheel that matches the box, then:
pip install -e .
animal-id --device cuda /data/recordings/cow.wav
```

`--device cuda` forces the GPU; omit it for auto (CUDA if available, else CPU). The model is small enough that CPU is fine for occasional files; GPU helps if you batch many clips.

## What it can name

Dog, Cat, Horse, Cow, Pig, Goat, Sheep, Donkey, Chicken, Turkey, Duck, Goose, Pigeon, Crow, Owl, Seagull, Bird, Lion / tiger, Wolf / wild canid, Mouse, Rodent, Cricket, Mosquito, Fly, Bee / wasp, Insect, Frog, Snake, Whale.

AudioSet also has generic parents (`Animal`, `Livestock`, …). If the model is sure it heard an animal but not which one, the report says `Animal (unspecified)`.

## Limits

- Trained on YouTube-style 10-second clips, not studio field recordings.
- Long files are split into overlapping 10-second windows; the strongest score per label across windows wins.
- AudioSet is multi-label (sigmoid), so Bark and Dog can both be high at once — they roll up to Dog.
- Shared sounds can collide (`Honk` is goose here; a car horn is a different AudioSet class).
- Fine-grained species ID needs a different model and labeled data.

## Python API

```python
from animal_id import identify_file

result = identify_file("meow.wav")
print(result.animal, result.confidence, result.message)
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Unit tests inject a fake classifier and do not download the neural net.
