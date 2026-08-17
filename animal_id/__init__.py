"""Identify the animal in a sound file."""

from animal_id.identify import Identification, identify_from_scores
from animal_id.pipeline import identify_file

__all__ = ["Identification", "identify_file", "identify_from_scores"]
