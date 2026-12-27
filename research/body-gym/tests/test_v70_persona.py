"""The character text stays original, and every setting has a comfort level the rules can use."""

import re

from body_gym.v70 import persona

from loopy.judgment.rules import EASE


def test_character_text_is_original_and_varied():
    words = persona.BRIEF + " ".join(s.text for s in persona.SETTINGS.values())
    assert not re.search(r"snoopy|wall-?e|woodstock|world.famous", words, re.I)
    assert len({s.text for s in persona.SETTINGS.values()}) == len(persona.SETTINGS) == 12
    assert set(EASE) == set(persona.SETTINGS)
