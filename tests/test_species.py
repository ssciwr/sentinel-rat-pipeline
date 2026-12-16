"""Tests for the species rules."""

import pytest

from sentinel_rat_pipeline.species import is_predator, without_blank


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        # rodents
        ({"order": "rodentia", "common_name": "rodent"}, False),
        ({"order": "Rodentia", "family": "Muridae", "genus": "Mus"}, False),
        ({"family": "Muridae", "common_name": "rodent"}, False),
        ({"family": "sciuridae", "genus": "funambulus"}, False),
        ({"genus": "Rattus", "species": "norvegicus"}, False),
        # predators, also without the word in the common name
        ({"order": "strigiformes", "common_name": "owl"}, True),
        ({"family": "felidae", "genus": "panthera", "common_name": "lion"}, True),
        ({"genus": "pavo", "common_name": "indian peafowl"}, True),
        ({"order": "squamata", "family": "colubridae"}, True),
        ({"order": "squamata", "family": "pythonidae"}, True),
        # not assessed, although some contain one of the words
        ({"order": "squamata", "common_name": "lizards and snakes"}, None),
        ({"order": "squamata", "family": "varanidae"}, None),
        ({"order": "primates", "common_name": "owl-faced monkey"}, None),
        ({"genus": "circaetus", "common_name": "black-chested snake-eagle"}, None),
        ({"genus": "polyplectron", "common_name": "grey peacock-pheasant"}, None),
        ({"class_name": "aves", "common_name": "bird"}, None),
        ({}, None),
        # only a common name
        ({"common_name": "black rat"}, False),
        ({"common_name": "Peacock"}, True),
        ({"common_name": "rat snake"}, True),
        ({"common_name": "guineafowl"}, None),
    ],
)
def test_is_predator(names: dict, expected: bool | None) -> None:
    assert is_predator(names) is expected


def test_without_blank() -> None:
    rat = {"genus": "Rattus", "common_name": None, "confidence": 0.6}
    unlikely_blank = {"common_name": "blank", "confidence": 0.3}
    likely_blank = {"common_name": "blank", "confidence": 0.9}

    assert without_blank([]) == []
    assert without_blank([rat, unlikely_blank]) == [rat]
    # the rat must not become the species if the classifier sees no animal
    # since it checked the max confidence first
    assert without_blank([rat, likely_blank]) == []
