"""Errors every library shares."""


class InputError(ValueError):
    """A file the tools cannot use as given: a trace without the table it needs, the wrong output format, a corrupt
    experiment.json, manifest.txt or JSON report. A command says why in one line; any other exception is a bug and
    keeps its traceback. (A ValueError, so callers that catch those keep working.)"""
