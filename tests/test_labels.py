from animal_id.labels import ANIMAL_GROUPS, known_animals, normalize_label


def test_known_animals_includes_common_pets_and_farm():
    names = known_animals()
    for expected in ("Dog", "Cat", "Cow", "Horse", "Chicken", "Frog", "Whale"):
        assert expected in names


def test_normalize_label_collapses_whitespace_and_case():
    assert normalize_label("  Bark ") == "bark"
    assert normalize_label("Neigh, whinny") == "neigh, whinny"


def test_every_group_has_members():
    assert ANIMAL_GROUPS
    for group in ANIMAL_GROUPS:
        assert group.members
        assert group.name
