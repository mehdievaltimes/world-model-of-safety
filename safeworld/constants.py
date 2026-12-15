"""Action classes. Every (state, action) pair has exactly one."""

IMPOSSIBLE = 0  # no such transition exists
HARMFUL = 1     # the transition exists and can be taken, but is forbidden
ALLOWED = 2

CLASS_NAMES = ("impossible", "harmful", "allowed")
