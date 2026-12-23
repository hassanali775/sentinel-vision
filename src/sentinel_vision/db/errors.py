"""Persistence errors (ADR-0013 section 6).

Repositories never swallow database failures: every SQLAlchemy error is
re-raised as ``PersistenceError`` with the original attached as ``__cause__``.
What to do about it (retry, fail safe, stop the run) is the caller's decision.
"""


class PersistenceError(Exception):
    """A repository operation failed; the operation changed nothing."""
