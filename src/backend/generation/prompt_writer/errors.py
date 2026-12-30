"""Errors and small shared helpers for the vendored H3 Prompt Writer."""

from __future__ import annotations


class PromptWriterError(Exception):
    """Structured failure raised while building or validating a prompt request."""

    def __init__(self, code: str, message: str, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


# Upstream modules call provider/validation failures ``ModelError``; the port keeps
# the name so the guide, audit and repair logic stays close to its source.
ModelError = PromptWriterError


class AssemblyError(PromptWriterError):
    """Invalid prompt-writer request parameters or media manifest."""
