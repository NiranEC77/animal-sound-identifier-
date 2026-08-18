# Devlog

## 2026-08-17 — First cut: file in, animal out

Captain asked if a very simple "here is a sound file, which animal is it?" system is possible, and mentioned a DGX if we need a small model.

Yes. I did not train anything. AudioSet already has the common animals (dog, cat, cow, horse, pig, chicken, duck, frog, a handful of birds, insects, whale). MIT's Audio Spectrogram Transformer is ~87M parameters, which is small on a DGX and acceptable on CPU for one-off files. First run just pulls ~350 MB of weights from Hugging Face.

Wrong first instinct: train a tiny classifier on ESC-50. That would have meant gathering clips, a training loop, and a 50-class toy label set, for a worse result than a public AudioSet checkpoint. Second instinct: YAMNet (3.7M, very cute). I still like it as a future CPU-only backend, but one model keeps the first version honest. AST is the one Hugging Face's audio-classification pipeline already speaks.

The interesting bit is not the net, it is the ontology collapse. AudioSet says "Bark" and "Bow-wow" and "Whimper (dog)" as separate events. A human asking "which animal?" wants `dog`. Generic parents (`Animal`, `Livestock`) are not a species — if that is all we get, we say `unknown animal` instead of guessing cow.

I kept the decision logic pure (scores in, identification out) so tests do not need CUDA or a 350 MB download. The cloud box here has no torch yet; the suite is written to pass without it. Real weights get exercised on the DGX.

What this will not do: tell a sparrow from a finch. If that is the next ask, BirdNET (or a fine-tune on our own clips) is the swap, not a bigger AST.

## 2026-08-17 — Remote UI

Captain wanted a small UI to do it from another machine, not only a CLI on the DGX. Gradio would have worked, but it is a heavy dependency and an awkward remote story. Replaced it with a single FastAPI page: bind `0.0.0.0`, drop a file or record in the browser, JSON at `POST /api/identify`. SSH tunnel documented for when the DGX is not on the same LAN. Optional shared token so we do not leave an identifier open on the lab network.

## 2026-08-17 — spark1 PEP 668

Captain ran `pip install -e '.[ui]'` from `~` on spark1. Two misses: Debian/Ubuntu marks system Python as externally managed, and that command has to run inside the clone. `animal-id` then was "command not found" because nothing installed. Added `scripts/serve.sh` so the DGX path is: cd to the repo, run the script, get a venv (and reuse CUDA torch if the box already has it). Then they pasted `/path/to/animal-sound-identifier-` literally from the README. Replaced that placeholder with the real clone URL and `~/code/animal-sound-identifier`. Opening :8080 landed on Open WebUI ("The Evenchen's Private Chat"). Default port is now 8765.
