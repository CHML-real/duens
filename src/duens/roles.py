"""Role interfaces: generators propose, critics score, evaluators verify.

A dual ensemble keeps these roles in separate objects. `check_separation`
refuses a configuration in which one object holds two roles, because a
model that grades its own answers is not an independent check.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

__all__ = ["Critic", "Evaluator", "Generator", "RoleConflict", "check_separation"]


@runtime_checkable
class Generator(Protocol):
    def generate(self, items: Sequence[Any]) -> Sequence[Any]: ...


@runtime_checkable
class Critic(Protocol):
    def score(self, items: Sequence[Any], answers: Sequence[Any]) -> Sequence[float]: ...


@runtime_checkable
class Evaluator(Protocol):
    def verify(self, items: Sequence[Any], answers: Sequence[Any]) -> Sequence[bool]: ...


class RoleConflict(ValueError):
    """The same object (or the same declared model family) holds two roles."""


def _family(obj: Any) -> Any:
    return getattr(obj, "family", None)


def check_separation(generators: Sequence[Any], critics: Sequence[Any], evaluators: Sequence[Any],
                     strict_family: bool = False) -> None:
    """Raise RoleConflict if an object appears in two roles, or an object lacks its
    role's method. With strict_family=True, an evaluator may not share a declared
    `family` attribute with any generator (e.g. the same base model)."""
    roles = {"generator": (generators, "generate"), "critic": (critics, "score"),
             "evaluator": (evaluators, "verify")}
    seen: dict[int, str] = {}
    for role, (objs, method) in roles.items():
        for o in objs:
            if not callable(getattr(o, method, None)):
                raise RoleConflict(f"{o!r} has no {method}() for role {role}")
            if id(o) in seen and seen[id(o)] != role:
                raise RoleConflict(f"{o!r} is both {seen[id(o)]} and {role}")
            seen[id(o)] = role
    if strict_family:
        gen_fams = {_family(g) for g in generators} - {None}
        for e in evaluators:
            if _family(e) in gen_fams:
                raise RoleConflict(f"evaluator {e!r} shares family {_family(e)!r} with a generator")
