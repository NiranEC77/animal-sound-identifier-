# Devlog

## 2026-08-17 — First cut: file in, animal out

Captain asked if a very simple "here is a sound file, which animal is it?" system is possible, and mentioned a DGX if we need a small model.

Yes. I did not train anything. AudioSet already has the common animals (dog, cat, cow, horse, pig, chicken, duck, frog, a handful of birds, insects, whale). MIT's Audio Spectrogram Transformer is ~87M parameters, which is small on a DGX and acceptable on CPU for one-off files. First run just pulls ~350 MB of weights from Hugging Face.

Wrong first instinct: train a tiny classifier on ESC-50. That would have meant gathering clips, a training loop, and a 50-class toy label set, for a worse result than a public AudioSet checkpoint. Second instinct: YAMNet (3.7M, very cute). I still like it as a future CPU-only backend, but one model keeps the first version honest. AST is the one Hugging Face's audio-classification pipeline already speaks.

The interesting bit is not the net, it is the ontology collapse. AudioSet says "Bark" and "Bow-wow" and "Whimper (dog)" as separate events. A human asking "which animal?" wants `dog`. Generic parents (`Animal`, `Livestock`) are not a species — if that is all we get, we say `unknown animal` instead of guessing cow.

I kept the decision logic pure (scores in, identification out) so tests do not need CUDA or a 350 MB download. The cloud box here has no torch yet; the suite is written to pass without it. Real weights get exercised on the DGX.

What this will not do: tell a sparrow from a finch. If that is the next ask, BirdNET (or a fine-tune on our own clips) is the swap, not a bigger AST.

I briefly started a second package under `src/animal_sound_identifier` while the `animal_id` layout was landing. Two CLIs is not simple. Deleted the duplicate, pointed pytest at the repo root, and kept `animal_id` as the one throat to choke. Classifier uses sigmoid (AudioSet is multi-label), which is the right call — my first pipeline draft would have softmaxed 527 classes and under-counted co-occurring Bark+Dog.
