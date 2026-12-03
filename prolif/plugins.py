"""Generic registry for plugin-style classes, discovered through entry points."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import singledispatchmethod
from importlib import import_module
from importlib.metadata import EntryPoint, PackageNotFoundError, entry_points
from typing import Any, Generic, TypeVar

__all__ = ["Registry"]

SpecT = TypeVar("SpecT")


class Registry(Generic[SpecT]):
    """Maps names and key classes to plugin specifications.

    Plugins are discovered lazily through an entry-point group: each entry point
    maps a plugin name to an object (usually a class) whose import is expected to
    call :meth:`register` — typically from ``__init_subclass__``. Nothing is
    imported until a plugin is actually requested through :meth:`get`. When the
    entry-point group is empty — e.g. when running from an uninstalled source
    checkout — the ``modules`` are imported instead: importing them is expected
    to register built-in plugins through the same mechanism.

    Parameters
    ----------
    group : str
        Entry-point group used to discover plugins.
    modules : Sequence[str] = ()
        Modules imported when the entry-point group is empty, so that built-in
        plugins can register themselves.
    """

    def __init__(self, group: str, *, modules: Sequence[str] = ()) -> None:
        self._group = group
        self._modules = tuple(modules)
        self._entry_points: tuple[EntryPoint, ...] | None = None
        self._by_name: dict[str, SpecT] = {}
        self._by_class: dict[type, SpecT] = {}

    def register(
        self,
        spec: SpecT,
        *,
        name: str,
        keys: Iterable[type] = (),
    ) -> None:
        """Registers ``spec`` under ``name`` and optionally under key classes.

        Registering the same specification twice is a no-op; conflicting
        registrations raise :class:`ValueError`.
        """
        if (existing := self._by_name.get(name)) is not None and existing != spec:
            raise ValueError(f"A plugin named {name!r} is already registered")
        for key in keys:
            if (existing := self._by_class.get(key)) is not None and existing != spec:
                raise ValueError(f"{key!r} is already registered to another plugin")
            self._by_class[key] = spec
        self._by_name[name] = spec

    @singledispatchmethod
    def get(self, query: Any) -> SpecT | None:
        """Returns the specification matching ``query``, or ``None``.

        Strings look up a plugin by name, classes look up a plugin registered
        for themselves or for the nearest of their parent classes (MRO order).
        Any other query type raises :class:`TypeError`.
        """
        raise TypeError(f"Unsupported lookup query of type {type(query).__name__!r}")

    @get.register
    def _get_by_name(self, name: str) -> SpecT | None:
        """Returns the specification registered as ``name``, or ``None``.

        If the plugin isn't registered yet, its entry point is loaded on demand:
        importing the plugin module is expected to trigger its registration.
        """
        if (spec := self._by_name.get(name)) is not None:
            return spec
        entry_points_ = self._discover()
        if (spec := self._by_name.get(name)) is not None:
            # e.g. registered by the builtin modules during discovery
            return spec
        entry_point = next((ep for ep in entry_points_ if ep.name == name), None)
        if entry_point is None:
            return None
        entry_point.load()
        if (spec := self._by_name.get(name)) is None:
            raise ValueError(
                f"Loading the entry point {name!r} didn't register a plugin under "
                "that name: the entry point name must match the name used when "
                f"registering. Registered plugins: {', '.join(sorted(self._by_name))}",
            )
        return spec

    @get.register
    def _get_by_class(self, key: type) -> SpecT | None:
        """Returns the specification registered for ``key`` or, failing that,
        for the nearest of its parent classes (MRO order), or ``None``."""
        if (spec := self._lookup_by_mro(key)) is not None:
            return spec
        self._discover()
        return self._lookup_by_mro(key)

    def names(self) -> set[str]:
        """Returns the names of all known plugins, without loading any."""
        entry_points_ = self._discover()
        return set(self._by_name) | {ep.name for ep in entry_points_}

    def _lookup_by_mro(self, key: type) -> SpecT | None:
        return next(
            (self._by_class[cls] for cls in key.__mro__ if cls in self._by_class),
            None,
        )

    def _discover(self) -> tuple[EntryPoint, ...]:
        """Returns the known entry points, running discovery on first use.

        When the group is empty, the builtin ``modules`` are imported so that
        they can register themselves (e.g. from an uninstalled source checkout).
        """
        if self._entry_points is None:
            try:
                discovered = tuple(entry_points(group=self._group))
            except PackageNotFoundError:
                # running from an uninstalled source checkout
                discovered = ()
            if not discovered:
                for module in self._modules:
                    import_module(module)
            self._entry_points = discovered
        return self._entry_points
