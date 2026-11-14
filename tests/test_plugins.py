"""Unit tests for the generic plugin registry (:mod:`prolif.plugins`)."""

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from typing import Any, NoReturn

import pytest

from prolif import plugins
from prolif.plugins import Registry


class FakeEntryPoint:
    """Stand-in for :class:`importlib.metadata.EntryPoint`.

    The registry only relies on ``name`` and ``load``, so a full entry point
    isn't needed here.
    """

    def __init__(self, name: str, loader: Callable[[], Any]) -> None:
        self.name = name
        self.loader = loader
        self.load_count = 0

    def load(self) -> Any:
        self.load_count += 1
        return self.loader()


def _never_loaded() -> NoReturn:
    raise AssertionError("the entry point should not have been loaded")


def _failing_loader() -> NoReturn:
    raise ImportError("missing optional dependency")


@dataclass
class RegistryConfig:
    """Declarative configuration for the :func:`registry` fixture.

    Attributes
    ----------
    entry_points : list[FakeEntryPoint]
        Entry points returned by discovery. Mutable so that tests can add one
        after the registry has been created.
    modules : tuple[str, ...]
        Modules imported when discovery finds no entry point.
    uninstalled : bool
        Simulate an uninstalled source checkout: discovery raises
        :class:`~importlib.metadata.PackageNotFoundError`.
    """

    entry_points: list[FakeEntryPoint] = field(default_factory=list)
    modules: tuple[str, ...] = ()
    uninstalled: bool = False


@pytest.fixture
def config(request: pytest.FixtureRequest) -> RegistryConfig:
    """Registry configuration: defaults, or ``request.param`` when the test
    parametrizes this fixture indirectly."""
    cfg: RegistryConfig = getattr(request, "param", RegistryConfig())
    return cfg


@pytest.fixture
def registry(
    config: RegistryConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> Registry[str]:
    """Registry under test, with entry point discovery patched out so that no
    installed package metadata is involved."""

    def discover(*, group: str) -> tuple[FakeEntryPoint, ...]:
        if config.uninstalled:
            raise PackageNotFoundError(group)
        return tuple(config.entry_points)

    monkeypatch.setattr(plugins, "entry_points", discover)
    return Registry("test.plugins", modules=config.modules)


class Base:
    pass


class Mid(Base):
    pass


class Leaf(Mid):
    pass


class Unregistered(Base):
    pass


class TestRegisterAndGet:
    def test_register_and_get_by_name(self, registry: Registry[str]) -> None:
        registry.register("the-spec", name="plug")
        assert registry.get("plug") == "the-spec"

    def test_get_unknown_name_returns_none(self, registry: Registry[str]) -> None:
        assert registry.get("nope") is None

    def test_get_loads_entry_point_on_demand(
        self,
        registry: Registry[str],
        config: RegistryConfig,
    ) -> None:
        def loader() -> str:
            registry.register("lazy-spec", name="plug")
            return "whatever"

        config.entry_points.append(FakeEntryPoint("plug", loader))
        assert registry.get("plug") == "lazy-spec"
        assert registry.get("plug") == "lazy-spec"
        # the entry point is loaded once, then the spec is cached
        assert config.entry_points[0].load_count == 1

    @pytest.mark.parametrize(
        "config",
        [RegistryConfig(entry_points=[FakeEntryPoint("plug", _failing_loader)])],
        indirect=True,
    )
    def test_get_load_failure_propagates(self, registry: Registry[str]) -> None:
        with pytest.raises(ImportError, match="missing optional dependency"):
            registry.get("plug")

    @pytest.mark.parametrize(
        "config",
        [
            RegistryConfig(
                entry_points=[FakeEntryPoint("plug", lambda: "no registration")],
            ),
        ],
        indirect=True,
    )
    def test_entry_point_that_doesnt_register_raises(
        self, registry: Registry[str]
    ) -> None:
        with pytest.raises(ValueError, match="didn't register a plugin"):
            registry.get("plug")

    def test_get_unsupported_query_type_raises(self, registry: Registry[str]) -> None:
        with pytest.raises(
            TypeError,
            match="Unsupported lookup query of type 'float'",
        ):
            registry.get(float("nan"))


class TestRegistrationConflicts:
    def test_duplicate_name_conflicting_spec_raises(
        self, registry: Registry[str]
    ) -> None:
        registry.register("first", name="plug")
        with pytest.raises(ValueError, match="already registered"):
            registry.register("second", name="plug")

    def test_duplicate_name_same_spec_is_a_noop(self, registry: Registry[str]) -> None:
        registry.register("same", name="plug")
        registry.register("same", name="plug")
        assert registry.get("plug") == "same"

    def test_duplicate_key_conflicting_spec_raises(
        self, registry: Registry[str]
    ) -> None:
        registry.register("first", name="plug", keys=(Mid,))
        with pytest.raises(ValueError, match="already registered"):
            registry.register("second", name="other", keys=(Mid,))


class TestNames:
    @pytest.mark.parametrize(
        "config",
        [RegistryConfig(entry_points=[FakeEntryPoint("lazy", _never_loaded)])],
        indirect=True,
    )
    def test_names_merges_specs_and_entry_points_without_loading(
        self,
        registry: Registry[str],
        config: RegistryConfig,
    ) -> None:
        registry.register("eager", name="eager")
        assert registry.names() == {"eager", "lazy"}
        assert config.entry_points[0].load_count == 0

    @pytest.mark.parametrize(
        "config",
        [RegistryConfig(modules=("pkg.first", "pkg.second"))],
        indirect=True,
    )
    def test_modules_imported_when_group_is_empty(
        self,
        registry: Registry[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        imported: list[str] = []

        def fake_import(module: str) -> None:
            imported.append(module)
            registry.register("builtin-spec", name="builtin")

        monkeypatch.setattr(plugins, "import_module", fake_import)
        assert registry.names() == {"builtin"}
        assert registry.get("builtin") == "builtin-spec"
        # discovery runs once: the modules are only imported once
        assert registry.names() == {"builtin"}
        assert imported == ["pkg.first", "pkg.second"]

    @pytest.mark.parametrize(
        "config",
        [
            RegistryConfig(
                entry_points=[FakeEntryPoint("plug", _never_loaded)],
                modules=("pkg.builtin",),
            ),
        ],
        indirect=True,
    )
    def test_modules_not_imported_when_entry_points_exist(
        self,
        registry: Registry[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        imported: list[str] = []
        monkeypatch.setattr(plugins, "import_module", imported.append)
        assert registry.names() == {"plug"}
        assert imported == []

    @pytest.mark.parametrize(
        "config",
        [RegistryConfig(modules=("pkg.builtin",), uninstalled=True)],
        indirect=True,
    )
    def test_uninstalled_checkout_imports_modules(
        self,
        registry: Registry[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        imported: list[str] = []
        monkeypatch.setattr(plugins, "import_module", imported.append)
        assert registry.names() == set()
        assert imported == ["pkg.builtin"]


class TestGetByClass:
    def test_exact_match(self, registry: Registry[str]) -> None:
        registry.register("base-spec", name="mid", keys=(Mid,))
        assert registry.get(Mid) == "base-spec"

    def test_nearest_registered_ancestor(self, registry: Registry[str]) -> None:
        registry.register("base-spec", name="mid", keys=(Mid,))

        class Direct(Mid):
            pass

        class Deep(Direct):
            pass

        assert registry.get(Direct) == "base-spec"
        assert registry.get(Deep) == "base-spec"

    def test_most_derived_registration_wins(self, registry: Registry[str]) -> None:
        registry.register("mid-spec", name="mid", keys=(Mid,))
        registry.register("leaf-spec", name="leaf", keys=(Leaf,))

        class Sub(Leaf):
            pass

        assert registry.get(Leaf) == "leaf-spec"
        assert registry.get(Sub) == "leaf-spec"
        assert registry.get(Mid) == "mid-spec"
        # an explicitly registered subclass wins over its parents
        registry.register("sub-spec", name="sub", keys=(Sub,))
        assert registry.get(Sub) == "sub-spec"

    def test_unregistered_base_classes_are_excluded(
        self, registry: Registry[str]
    ) -> None:
        registry.register("mid-spec", name="mid", keys=(Mid,))
        # querying a parent of a registered key must not match anything
        assert registry.get(Base) is None
        assert registry.get(object) is None
        # a class whose ancestors are all unregistered must not silently match
        assert registry.get(Unregistered) is None

    def test_get_by_class_without_any_registration(
        self, registry: Registry[str]
    ) -> None:
        assert registry.get(Mid) is None
