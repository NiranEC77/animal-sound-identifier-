from animal_id.identify import identify_from_scores


def test_bark_rolls_up_to_dog():
    result = identify_from_scores(
        {
            "Bark": 0.91,
            "Dog": 0.72,
            "Animal": 0.40,
            "Speech": 0.05,
        }
    )
    assert result.animal == "Dog"
    assert result.confidence == 0.91
    assert result.hits[0].evidence[0].label == "Bark"


def test_meow_rolls_up_to_cat():
    result = identify_from_scores({"Meow": 0.8, "Cat": 0.5, "Dog": 0.1})
    assert result.animal == "Cat"


def test_bleat_can_surface_both_goat_and_sheep():
    result = identify_from_scores({"Bleat": 0.6, "Goat": 0.55, "Sheep": 0.2})
    names = [hit.animal for hit in result.hits]
    assert names[0] == "Goat"
    assert "Sheep" in names


def test_below_threshold_is_not_an_animal():
    result = identify_from_scores(
        {"Speech": 0.8, "Music": 0.4, "Dog": 0.02},
        threshold=0.15,
    )
    assert result.animal is None
    assert "No animal detected" in result.message


def test_generic_animal_fallback_when_no_species_clears():
    result = identify_from_scores(
        {"Animal": 0.4, "Speech": 0.2, "Bark": 0.05},
        threshold=0.15,
    )
    assert result.animal == "Animal (unspecified)"


def test_raw_top_is_sorted():
    result = identify_from_scores({"B": 0.2, "A": 0.9, "C": 0.1}, top_k=2)
    assert [item.label for item in result.raw_top] == ["A", "B"]
