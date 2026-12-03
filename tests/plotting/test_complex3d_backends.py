"""Tests for Complex3D backend discovery, lookup, and setup ordering."""

import tomllib
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from prolif.plotting.complex3d.base import (
    Complex3DBaseGridBackendSettings,
    Complex3DGridBackend,
    available_backends,
    get_backend,
)
from prolif.plotting.complex3d.py3dmol_backend import Py3DmolBackend, Py3DmolSettings
from prolif.plotting.complex3d.pymol_backend import PyMOLBackend, PyMOLSettings

GROUP = "prolif.plotting.complex3d.backends"
EXPECTED_BACKENDS = {
    "py3dmol": "prolif.plotting.complex3d.py3dmol_backend:Py3DmolBackend",
    "pymol": "prolif.plotting.complex3d.pymol_backend:PyMOLBackend",
}


@dataclass
class OrphanSettings(Complex3DBaseGridBackendSettings[dict[str, dict]]):
    """Settings for a backend that was never registered."""

    ligand_style: dict[str, dict] = field(default_factory=dict)
    residues_style: dict[str, dict] = field(default_factory=dict)
    protein_style: dict[str, dict] = field(default_factory=dict)
    peptide_style: dict[str, dict] = field(default_factory=dict)
    interaction_style: dict = field(default_factory=dict)


class TestEntryPointDeclaration:
    def test_declared_in_pyproject(self) -> None:
        pyproject = Path(__file__).parents[2] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text())
        declared = data["project"]["entry-points"][GROUP]
        assert declared == EXPECTED_BACKENDS

    def test_installed_entry_points_match_declarations(self) -> None:
        installed = {ep.name for ep in entry_points(group=GROUP)}
        assert set(EXPECTED_BACKENDS) <= installed

    def test_entry_points_point_to_grid_backends(self) -> None:
        for name in EXPECTED_BACKENDS:
            spec = get_backend(name)
            assert issubclass(spec.backend, Complex3DGridBackend)
            assert issubclass(spec.settings, Complex3DBaseGridBackendSettings)


class TestBackendLookup:
    @pytest.mark.parametrize(
        ("name", "backend", "settings"),
        [
            ("py3dmol", Py3DmolBackend, Py3DmolSettings),
            ("pymol", PyMOLBackend, PyMOLSettings),
        ],
    )
    def test_get_backend_by_name(
        self,
        name: str,
        backend: type,
        settings: type,
    ) -> None:
        spec = get_backend(name)
        assert spec.name == name
        assert spec.backend is backend
        assert spec.settings is settings

    @pytest.mark.parametrize(
        ("settings", "backend"),
        [
            (Py3DmolSettings(), Py3DmolBackend),
            (PyMOLSettings(), PyMOLBackend),
        ],
    )
    def test_get_backend_by_settings_instance(
        self,
        settings: Complex3DBaseGridBackendSettings,
        backend: type,
    ) -> None:
        assert get_backend(settings).backend is backend

    def test_derived_settings_resolve_to_parent_backend(self) -> None:
        @dataclass
        class CustomPyMOLSettings(PyMOLSettings):
            group_id: str = "custom"

        @dataclass
        class DerivedAgain(CustomPyMOLSettings):
            screenshot_timeout: float = 1.0

        for settings in (CustomPyMOLSettings(), DerivedAgain()):
            spec = get_backend(settings)
            assert spec.backend is PyMOLBackend
            assert spec.settings is PyMOLSettings

    def test_unregistered_settings_raise(self) -> None:
        with pytest.raises(ValueError, match="No backend matches"):
            get_backend(OrphanSettings())

    def test_base_settings_are_never_matched(self) -> None:
        # base classes must not be registered, even after discovery
        base_settings = Complex3DBaseGridBackendSettings[dict](
            ligand_style={},
            residues_style={},
            protein_style={},
            peptide_style={},
            interaction_style={},
        )
        with pytest.raises(ValueError, match="No backend matches"):
            get_backend(base_settings)


class TestAvailableBackends:
    def test_lists_builtin_backends(self) -> None:
        assert set(EXPECTED_BACKENDS) <= set(available_backends())
        assert available_backends() == sorted(available_backends())

    def test_grid_backends(self) -> None:
        assert set(EXPECTED_BACKENDS) <= set(available_backends(grid=True))
        for name in available_backends(grid=True):
            assert issubclass(get_backend(name).backend, Complex3DGridBackend)


class TestPyMOLGridSetup:
    def test_grid_settings_are_applied_after_clearing(self) -> None:
        # reinitialize resets PyMOL settings, including grid_mode: grid settings
        # must therefore be sent after the view has been cleared.
        commands: list[str] = []
        settings = PyMOLSettings(handler=commands.append)
        backend = PyMOLBackend(settings)
        backend.grid_setup()

        reinitialize = commands.index("reinitialize")
        assert commands.count("reinitialize") == 1
        assert reinitialize < commands.index("set grid_mode, 1")
        assert reinitialize < commands.index(
            f"set grid_max, {settings.n_rows * settings.n_columns}",
        )
