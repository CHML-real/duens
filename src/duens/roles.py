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


def check_separation(generators: Sequence[Any], critics: Sequence[Any], evaluators: Sequence[Any],
                     strict_family: bool = False) -> None:
    """Raise RoleConflict if an object appears in two roles, or an object lacks its
    role's method. Identical declared `backend_id` values are prohibited across roles.
    Strict mode requires declared backend IDs when multiple roles are present.
    It also requires distinct declared families between generators and evaluators."""
    roles = {"generator": (generators, "generate"), "critic": (critics, "score"),
             "evaluator": (evaluators, "verify")}
    seen: dict[int, str] = {}
    backends: dict[str, str] = {}
    require_backend = strict_family and sum(bool(objects) for objects, _ in roles.values()) > 1
    for role, (objs, method) in roles.items():
        for o in objs:
            if not callable(getattr(o, method, None)):
                raise RoleConflict(f"{o!r} has no {method}() for role {role}")
            if id(o) in seen and seen[id(o)] != role:
                raise RoleConflict(f"{o!r} is both {seen[id(o)]} and {role}")
            seen[id(o)] = role
            backend = getattr(o, "backend_id", None)
            if backend is None and require_backend:
                raise RoleConflict(f"{o!r} must declare a backend_id for strict separation")
            if backend is not None:
                if not isinstance(backend, str) or not backend.strip():
                    raise RoleConflict("backend_id must be a non-empty string")
                previous = backends.setdefault(backend.strip(), role)
                if previous != role:
                    raise RoleConflict(f"backend {backend!r} is used for both {previous} and {role}")
    if strict_family and generators and evaluators:
        gen_fams = {_declared_family(g) for g in generators}
        for evaluator in evaluators:
            family = _declared_family(evaluator)
            if family in gen_fams:
                raise RoleConflict(f"evaluator {evaluator!r} shares family {family!r} with a generator")


def _declared_family(obj: Any) -> str:
    family = getattr(obj, "family", None)
    if not isinstance(family, str) or not family.strip():
        raise RoleConflict(f"{obj!r} must declare a non-empty family for strict separation")
    return family.strip().casefold()
