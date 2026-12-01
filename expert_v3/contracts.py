from dataclasses import dataclass
from enum import Enum

class Status(str, Enum):
    COMPLETE='complete'
    BLOCKED='blocked'
    ROTATE='rotate'
    RECOVER='recover'
    TERMINAL='terminal'

@dataclass
class TaskResult:
    status: Status
    reason: str
    proposal: object = None

