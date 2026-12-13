"""The Back/Forward history on its own (no window)."""

import pytest

from spirit_guide.history import History


def walked(*places):
    history = History(places[0])
    for place in places[1:]:
        history.visit(place)
    return history


def test_back_and_forward_retrace_the_steps():
    """Catches: Back or Forward landing anywhere but the neighbouring step."""
    history = walked("a", "b", "c")
    assert (history.back(), history.back(), history.back()) == ("b", "a", None)
    assert (history.forward(), history.forward(), history.forward()) == ("b", "c", None)
    assert history.current == "c"


def test_a_new_step_after_back_drops_forward():
    """Catches: old Forward steps surviving after the person went somewhere new."""
    history = walked("a", "b", "c")
    history.back()
    history.visit("d")
    assert not history.can_forward()
    assert history.back() == "b"


def test_the_same_place_twice_is_one_step():
    """Catches: repeats (also: re-showing the current place must not wipe Forward)."""
    history = walked("a", "b")
    assert history.visit("b") is False
    history.back()
    assert history.visit("a") is False and history.can_forward()
    assert history.back() is None


def test_places_that_no_longer_exist_are_skipped():
    """Catches: Back landing on a deleted place, or giving up when only impossible places remain."""
    history = walked("a", "gone", "gone2", "d")
    exists = lambda place: not place.startswith("gone")
    assert history.can_back(exists) and history.previous(exists) == "a"
    assert history.back(exists) == "a"
    assert history.forward(exists) == "d"
    only_gone = walked("a", "gone")
    only_gone.back()
    assert not only_gone.can_forward(exists) and only_gone.forward(exists) is None and only_gone.current == "a"


def test_nowhere_to_go_changes_nothing():
    """Catches: Back at the start or Forward at the end moving or raising."""
    history = History("a")
    assert not history.can_back() and not history.can_forward()
    assert history.back() is None and history.forward() is None and history.current == "a"


def test_the_oldest_places_are_forgotten_beyond_the_limit():
    """Catches: a history that grows without end."""
    history = History(0, limit=3)
    for place in (1, 2, 3, 4):
        history.visit(place)
    assert (history.back(), history.back(), history.back()) == (3, 2, None)
    with pytest.raises(ValueError):
        History(0, limit=1)
