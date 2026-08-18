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
animal-id --list-animals
```

Example:

```
Animal: dog
Confidence: 61%
Evidence: Bark
Top AudioSet labels: Bark 61%, Dog 22%, Animal 10%
```

Exit codes: `0` animal found, `3` no animal, `2` bad args / missing file, `1` runtime error.

## Remote UI (spark1 / DGX)

Ubuntu blocks system `pip`. Clone the repo first — there is no `/path/to/...` folder.

```bash
mkdir -p ~/code
git clone -b cursor/animal-sound-identifier-9a82 https://github.com/NiranEC77/animal-sound-identifier-.git ~/code/animal-sound-identifier
cd ~/code/animal-sound-identifier
./scripts/serve.sh
```

First run creates `.venv`, installs the UI extra there, then serves. It binds **port 8765** (not 8080 — that is often Open WebUI on this lab). Then:

- **Same network:** open `http://<spark1-ip>:8765`
- **Not on that network:** tunnel it:

```bash
ssh -L 8765:127.0.0.1:8765 niranec@spark1
```

and open `http://127.0.0.1:8765` on your laptop.

The page title is **Which animal was that?** If you see an Open WebUI login, you are on the wrong port.

The page accepts a file drop, a file picker, or a microphone recording from the browser. There is also `POST /api/identify` (multipart field `file`) if you want to curl it.

Optional shared secret so the port is not open to the whole LAN:

```bash
animal-id --serve --token pick-a-secret
# or:  export ANIMAL_ID_TOKEN=pick-a-secret
```

`--host`, `--port`, and `--ui` (alias of `--serve`) work as expected. Extra flags go on the script: `./scripts/serve.sh --token pick-a-secret`.

To run the CLI by hand after the venv exists:

```bash
source .venv/bin/activate
animal-id --serve
```

## DGX / GPU

The CLI uses CUDA automatically when PyTorch can see a GPU.

```bash
# Use the DGX CUDA wheel that matches the box, then:
pip install -e .
animal-id --device cuda /data/recordings/cow.wav
```

`--device auto` (default) picks CUDA if available, otherwise CPU. The model is small enough that CPU is fine for occasional files; GPU helps if you batch many clips.

## What it can name

dog, cat, horse, cow, pig, goat, sheep, chicken, turkey, duck, goose, bird, pigeon, crow, owl, frog, snake, whale, rodent, cricket, mosquito, fly, bee or wasp, lion or tiger, wolf or dog.

AudioSet also has generic parents (`Animal`, `Livestock`, …). If the model is sure it heard an animal but not which one, the report says `unknown animal`.

## Limits

- Trained on YouTube-style 10-second clips, not studio field recordings.
- Long files are split into overlapping 10-second windows; the strongest label per window wins.
- Shared sounds can collide (`Honk` is goose here; a car horn is a different AudioSet class).
- Fine-grained species ID needs a different model and labeled data.

## Python API

```python
from animal_id import identify_file

result = identify_file("meow.wav")
print(result.animal, result.confidence)
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Unit tests inject a fake classifier and do not download the neural net.
