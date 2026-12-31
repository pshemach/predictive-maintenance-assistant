"""Failures the application expects. Each carries a short code that is safe to log and return."""


class DraftFailed(Exception):
    """No safe draft could be produced, so the standard template must be used."""

    def __init__(self, reason: str, retry: bool = False):
        super().__init__(reason)
        self.reason = reason
        self.retry = retry


class InvalidRequest(Exception):
    """The caller sent something this service does not accept."""


class PredictionUnavailable(Exception):
    """The failure prediction could not be made."""
