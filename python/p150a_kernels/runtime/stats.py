"""Record of the programs actually built in the queue."""
import json

from ..backends import registry


def stats():
    """Call count and plan of each program."""
    b = registry.backend()
    b.synchronize()
    return json.loads(b.library().stats())


def reset_stats():
    registry.backend().library().reset_stats()
