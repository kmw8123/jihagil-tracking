"""Map token adapter. One fresh reserve per journey, never a floor assignment."""
from dataclasses import dataclass
import json

from .model import Select


def permits(values):
    """Only parse transient register(...).permits from gate.mjs."""
    active = {}
    if not isinstance(values,dict):
        return active
    for key, token in values.items():
        if key not in ('-1','1') or not isinstance(token,str):
            return {}
        try:
            identity = json.loads(token)
        except (ValueError,RecursionError):
            return {}
        if (not isinstance(identity,list) or len(identity)!=2
                or not isinstance(identity[0],str)
                or type(identity[1]) not in (str,int) or identity[1]==''):
            return {}
        active[int(key)] = token
    if len(set(active.values()))!=len(active):
        return {}
    return active


@dataclass(frozen=True)
class Proposal:
    walk: complex
    candidate: complex
    start: int
    brake: int
    paired_token: str | None


class Reserve:
    """The caller must drop permits on invalidated beam, map or journey change."""
    def __init__(self):
        self.model = Select()

    def step(self,frame,bins,active):
        doors = permits(active)
        q = self.model.step(frame,bins,doors)
        return Proposal(q.vectors[0],q.vectors[-1],q.up,q.brake,doors.get(q.brake))
