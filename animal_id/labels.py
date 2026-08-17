"""Map AudioSet event labels onto animal identities.

The MIT AST checkpoint is trained on AudioSet (multi-label). Many animal
classes are vocalizations (Bark, Meow, Moo) rather than the animal name, so
we roll those up before ranking.
"""

from __future__ import annotations

from dataclasses import dataclass


def normalize_label(name: str) -> str:
    return " ".join(name.strip().lower().split())


@dataclass(frozen=True)
class AnimalGroup:
    name: str
    members: tuple[str, ...]


# Exact AudioSet display names (YAMNet / AST). Extra names are ignored if the
# loaded checkpoint does not include them.
ANIMAL_GROUPS: tuple[AnimalGroup, ...] = (
    AnimalGroup(
        "Dog",
        ("Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)"),
    ),
    AnimalGroup("Cat", ("Cat", "Purr", "Meow", "Hiss", "Caterwaul")),
    AnimalGroup("Horse", ("Horse", "Clip-clop", "Neigh, whinny", "Snort (horse)", "Nicker")),
    AnimalGroup("Cow", ("Cattle, bovinae", "Moo")),
    AnimalGroup("Pig", ("Pig", "Oink")),
    AnimalGroup("Goat", ("Goat", "Bleat")),
    AnimalGroup("Sheep", ("Sheep", "Bleat")),
    AnimalGroup("Donkey", ("Donkey, ass", "Donkey")),
    AnimalGroup(
        "Chicken",
        ("Chicken, rooster", "Cluck", "Crowing, cock-a-doodle-doo"),
    ),
    AnimalGroup("Turkey", ("Turkey", "Gobble")),
    AnimalGroup("Duck", ("Duck", "Quack")),
    AnimalGroup("Goose", ("Goose", "Honk")),
    AnimalGroup("Pigeon", ("Pigeon, dove", "Coo")),
    AnimalGroup("Crow", ("Crow", "Caw")),
    AnimalGroup("Owl", ("Owl", "Hoot")),
    AnimalGroup("Seagull", ("Gull, seagull", "Gull")),
    AnimalGroup(
        "Bird",
        (
            "Bird",
            "Bird vocalization, bird call, bird song",
            "Chirp, tweet",
            "Squawk",
            "Bird flight, flapping wings",
        ),
    ),
    AnimalGroup("Lion / tiger", ("Roaring cats (lions, tigers)", "Roar")),
    AnimalGroup("Wolf / wild canid", ("Canidae, dogs, wolves",)),
    AnimalGroup("Mouse", ("Mouse",)),
    AnimalGroup("Rodent", ("Rodents, rats, mice",)),
    AnimalGroup("Cricket", ("Cricket",)),
    AnimalGroup("Mosquito", ("Mosquito",)),
    AnimalGroup("Fly", ("Fly, housefly",)),
    AnimalGroup("Bee / wasp", ("Bee, wasp, etc.",)),
    AnimalGroup("Insect", ("Insect", "Buzz")),
    AnimalGroup("Frog", ("Frog", "Croak")),
    AnimalGroup("Snake", ("Snake", "Rattle")),
    AnimalGroup("Whale", ("Whale vocalization",)),
)

# Too generic to report as the identified animal unless nothing specific fires.
GENERIC_ANIMAL_LABELS: tuple[str, ...] = (
    "Animal",
    "Domestic animals, pets",
    "Livestock, farm animals, working animals",
    "Wild animals",
    "Fowl",
)

KNOWN_ANIMAL_LABELS: frozenset[str] = frozenset(
    normalize_label(label)
    for group in ANIMAL_GROUPS
    for label in group.members
) | frozenset(normalize_label(label) for label in GENERIC_ANIMAL_LABELS)


def known_animals() -> list[str]:
    return [group.name for group in ANIMAL_GROUPS]
