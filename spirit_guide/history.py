"""Back and Forward through the places a person has been. No window code, no knowledge of what a place is.

A place is any value that can be compared with `==` (a tuple, a string, ...). The history only remembers the order.
Going somewhere new drops the Forward steps, like a browser; the same place twice in a row is one step; a place that
no longer exists is skipped when moving (the caller passes `exists`, a function place -> bool).
"""

DEFAULT_LIMIT = 100  # oldest places are forgotten beyond this many


class History:
    def __init__(self, start, limit=DEFAULT_LIMIT):
        if limit < 2:
            raise ValueError("a history needs room for at least two places")
        self._places = [start]
        self._at = 0
        self._limit = limit

    @property
    def current(self):
        return self._places[self._at]

    def visit(self, place):
        """Record a new place. Returns False (and records nothing) when it is the place already shown."""
        if place == self.current:
            return False
        del self._places[self._at + 1:]
        self._places.append(place)
        if len(self._places) > self._limit:
            del self._places[0]
        self._at = len(self._places) - 1
        return True

    def _find(self, direction, exists):
        """Index of the nearest place in this direction (-1 back, +1 forward) that exists, or None."""
        i = self._at + direction
        while 0 <= i < len(self._places):
            if exists is None or exists(self._places[i]):
                return i
            i += direction
        return None

    def previous(self, exists=None):
        """The place Back would go to, or None."""
        i = self._find(-1, exists)
        return None if i is None else self._places[i]

    def can_back(self, exists=None):
        return self._find(-1, exists) is not None

    def can_forward(self, exists=None):
        return self._find(1, exists) is not None

    def back(self, exists=None):
        """Move one place back, skipping places that no longer exist. Returns the new place, or None if there is nowhere to go."""
        return self._move(-1, exists)

    def forward(self, exists=None):
        """Move one place forward, skipping places that no longer exist. Returns the new place, or None."""
        return self._move(1, exists)

    def _move(self, direction, exists):
        i = self._find(direction, exists)
        if i is None:
            return None
        self._at = i
        return self.current
