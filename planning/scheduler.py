"""Which device does the work? A fixed rule, and every decision says why each other device was not chosen.

Uses what devices say about themselves (capability adverts and a live check) and, for devices that are offline now,
where memory says a project was last seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from mesh.selection import Need, Offer, rank, score

RUN, QUEUE, REFUSE = "run", "queue", "refuse"


@dataclass
class Schedule:
    action: str  # run now, queue for later, or refuse
    device_id: Optional[str]
    reason: str  # one sentence for the owner
    considered: Dict[str, str] = field(default_factory=dict)  # every device and what was found

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _name(offer: Offer) -> str:
    return offer.name or offer.capabilities.get("name") or offer.device_id


def choose_device(offers: Sequence[Offer], *, tools: Sequence[str] = (), project: Optional[str] = None,
                  named: Optional[str] = None, named_why: str = "", prefer: Optional[str] = None,
                  can_queue: bool = False) -> Schedule:
    """`named` is the device the owner asked for: no other one is used instead. `named_why` says how that is known, if
    not from this message. `prefer` wins when it is suitable
    (opening an app belongs on the device in front of the owner)."""
    need = Need(tools=tuple(tools), project=project, allow_low_battery=named is not None)
    by_id = {o.device_id: o for o in offers}
    pool = [o for o in offers if named in (None, o.device_id)]
    good, refused = rank(pool, need)
    considered = {_name(by_id[d]): why for d, why in refused.items()}
    considered.update({_name(o): f"suitable, score {score(o):.1f}" for o in good})
    if named is not None:
        considered.update({_name(o): f"not used: {named_why}" if named_why else "not the device you named" for o in offers if o.device_id != named})

    if good:
        best = next((o for o in good if o.device_id == prefer), good[0])
        why = (named_why or "you named it" if named else "it is the device you are using" if best.device_id == prefer
               else f"it has {project}" if project and len(good) == 1
               else "it is the only suitable device" if len(good) == 1 else "it has the most free capacity")
        return Schedule(RUN, best.device_id, f"Using {_name(best)}: {why}.", considered)

    if named is not None and named not in by_id:
        return Schedule(REFUSE, None, "That device is not paired with this one.", considered)
    holders = [o for o in pool if project is None or project in (o.capabilities.get("projects") or [])]
    if project is not None and not holders:
        where = f"{_name(by_id[named])} does not have" if named else "No known device has"
        return Schedule(REFUSE, None, f"{where} a project called {project}.", considered)
    offline = [o for o in holders if not o.online]
    if offline and can_queue:
        # Prefer the one seen last. Other holders are online but unsuitable, which `considered` explains.
        target = max(offline, key=lambda o: (o.capabilities.get("sent_at") or 0, o.device_id))
        what = f", which has {project}," if project else ""
        return Schedule(QUEUE, target.device_id, f"{_name(target)}{what} is offline.", considered)
    reasons = "; ".join(f"{_name(o)} {refused[o.device_id]}" for o in holders) or "no device is known"
    return Schedule(REFUSE, None, f"No device can do this now: {reasons}.", considered)


def offers_text(considered: Dict[str, str]) -> List[str]:
    return [f"{name}: {why}" for name, why in considered.items()]
