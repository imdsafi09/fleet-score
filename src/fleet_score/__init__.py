"""A scorecard for multi-robot SLAM: is each robot right, and do their maps agree?"""

__version__ = "0.1.0"


class ScoreError(Exception):
    """A problem the user can fix; shown without a traceback."""
