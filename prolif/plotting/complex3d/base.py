from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    NamedTuple,
    TypeVar,
    cast,
    overload,
)

from rdkit import Chem

from prolif.plotting.utils import separated_interaction_colors
from prolif.plugins import Registry
from prolif.residue import ResidueId
from prolif.typeshed import Component

if TYPE_CHECKING:
    from prolif.molecule import Molecule
    from prolif.plotting.complex3d.py3dmol_backend import (
        Py3DmolBackend,
        Py3DmolSettings,
    )
    from prolif.plotting.complex3d.pymol_backend import PyMOLBackend, PyMOLSettings
    from prolif.residue import Residue

_RING_SYSTEMS = ("PiStacking", "EdgeToFace", "FaceToFace")


class Complex3DBackendSpec(NamedTuple):
    name: str
    backend: type["Complex3DBackend"]
    settings: type["Complex3DBaseBackendSettings"]


COMPLEX3D_BACKENDS: Registry[Complex3DBackendSpec] = Registry(
    "prolif.plotting.complex3d.backends",
    modules=(
        "prolif.plotting.complex3d.py3dmol_backend",
        "prolif.plotting.complex3d.pymol_backend",
    ),
)


def get_backend(backend: "str | Complex3DBaseBackendSettings") -> Complex3DBackendSpec:
    """Returns the :class:`Complex3DBackendSpec` matching with ``backend``.

    A settings instance matches its own class, or the nearest registered class
    among its parents (MRO order) — subclassing the settings of an existing
    backend to tweak its defaults doesn't require re-registering it.
    """
    if isinstance(backend, str):
        query: str | type = backend
        reason = f"Unknown backend {backend!r}"
    else:
        query = type(backend)
        reason = (
            f"No backend matches the settings class {type(backend).__name__!r} "
            "or any of its parent classes"
        )
    spec = COMPLEX3D_BACKENDS.get(query)
    if spec is None:
        known = ", ".join(sorted(COMPLEX3D_BACKENDS.names()))
        raise ValueError(f"{reason}. Known backends: {known}")
    return spec


@overload
def get_3d_plot_backend(
    backend: "Literal['py3dmol'] | Py3DmolSettings",
) -> "Py3DmolBackend": ...
@overload
def get_3d_plot_backend(
    backend: "Literal['pymol'] | PyMOLSettings",
) -> "PyMOLBackend": ...
@overload
def get_3d_plot_backend(
    backend: "str | Complex3DBaseBackendSettings",
) -> "Complex3DBackend": ...
def get_3d_plot_backend(
    backend: "str | Complex3DBaseBackendSettings",
) -> "Complex3DBackend":
    """Get the backend for making 3D plots."""
    spec = get_backend(backend)
    settings = (
        backend
        if isinstance(backend, Complex3DBaseBackendSettings)
        else spec.settings()  # type: ignore[call-arg]
    )
    return spec.backend(settings)


def available_backends(*, grid: bool = False) -> list[str]:
    """Lists the names of the known backends.

    Parameters
    ----------
    grid : bool = False
        Only keep backends that support grid plots (``compare``). Backends that
        fail to import (e.g. missing optional dependency) are excluded.
    """
    names = sorted(COMPLEX3D_BACKENDS.names())
    if not grid:
        return names
    grid_backends = []
    for name in names:
        try:
            spec = COMPLEX3D_BACKENDS.get(name)
        except ImportError:
            # optional dependency not installed
            continue
        if spec is not None and issubclass(spec.backend, Complex3DGridBackend):
            grid_backends.append(name)
    return grid_backends


StyleT = TypeVar("StyleT")
StyleT_contra = TypeVar("StyleT_contra", contravariant=True)


@dataclass
class Complex3DBaseBackendSettings(Generic[StyleT]):
    """
    Attributes
    ----------
    ligand_style : StyleT
        Style object for the ligand.
    residues_style : StyleT
        Style object for any residue involved in interactions.
    protein_style : StyleT
        Style object for the protein.
    peptide_style : StyleT
        Style object for the ligand as a peptide if appropriate.
    interaction_style: dict[str, Any]
        Style object for the interaction lines.
    colors : dict[str, str]
        Dictionnary of colors used in the plot for interactions.
    color_overrides : dict[ResidueId, str]
        Dictionnary of colors used to override the default color for specific residues.
        Note that this needs to be a valid color or color command for the backend.
    peptide_threshold : int = 5
        Ligands with this number of residues or more will be displayed using
        :attr:`peptide_style` in addition to the :attr:`ligand_style`.
    ligand_displayed_atom : dict[str, int]
        Which atom should be used to display an atom-to-atom interaction for the ligand.
        Refers to the order defined in the SMARTS pattern used in interaction
        definition. Interactions not specified here use ``0`` by default.
    protein_displayed_atom : dict[str, int]
        Same as :attr:`ligand_displayed_atom` for the protein.
    ligand_ring_interactions : set[str]
        Which interactions should be displayed using the centroid instead of using
        :attr:`ligand_displayed_atom` for the ligand.
    protein_ring_interactions : set[str]
        Which interactions should be displayed using the centroid instead of using
        :attr:`protein_displayed_atom` for the protein.
    bridged_interactions : dict[str, str]
        For bridged-interactions such as WaterBridge. The key is the interaction name,
        and the value is the name of the molecule in the metadata indices dictionary.
    """

    ligand_style: StyleT
    residues_style: StyleT
    protein_style: StyleT
    peptide_style: StyleT
    interaction_style: dict[str, Any]
    colors: dict[str, str] = field(
        default_factory=lambda: {**separated_interaction_colors}
    )
    color_overrides: dict[ResidueId, str] = field(default_factory=dict)
    peptide_threshold: int = 5
    ligand_displayed_atoms: dict = field(
        default_factory=lambda: {
            "HBDonor": 1,
            "XBDonor": 1,
        }
    )
    protein_displayed_atoms: dict = field(
        default_factory=lambda: {
            "HBAcceptor": 1,
            "XBAcceptor": 1,
        }
    )
    ligand_ring_interactions: set[str] = field(
        default_factory=lambda: {*_RING_SYSTEMS, "PiCation"}
    )
    protein_ring_interactions: set[str] = field(
        default_factory=lambda: {*_RING_SYSTEMS, "CationPi"}
    )
    bridged_interactions: dict[str, str] = field(
        default_factory=lambda: {"WaterBridge": "water"}
    )

    @contextmanager
    def overrides(self, **kwargs: Any) -> Iterator[None]:
        """
        Context manager to temporarily override settings.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments corresponding to the attributes of the settings.
        """
        original_values = {key: getattr(self, key) for key in kwargs}
        try:
            for key, value in kwargs.items():
                setattr(self, key, value)
            yield
        finally:
            for key, value in original_values.items():
                setattr(self, key, value)


BackendSettingsT = TypeVar("BackendSettingsT", bound=Complex3DBaseBackendSettings)
ModelT = TypeVar("ModelT")
InterfaceT = TypeVar("InterfaceT")


class Complex3DBackend(
    ABC, Generic[BackendSettingsT, StyleT_contra, ModelT, InterfaceT]
):
    """ABC for a 3D visualization backend.

    All methods that aren't marked with ``@abstractmethod`` have default
    implementations that should be called by the child implementation.
    """

    settings: BackendSettingsT
    interface: InterfaceT
    models: dict[Component, ModelT]
    residues: dict["ResidueId", Component]
    molecules: dict[Component, "Molecule"]
    _model_count: int

    def __init_subclass__(
        cls,
        settings: type[Complex3DBaseBackendSettings] | None,
        backend: str | None = None,
    ) -> None:
        """Registers new Complex3D backends.

        If no ``settings`` is specified, the class is not registered (e.g. for base
        classes).
        """
        if settings is not None:
            name = backend or cls.__name__.lower().replace("backend", "")
            COMPLEX3D_BACKENDS.register(
                Complex3DBackendSpec(name=name, backend=cls, settings=settings),
                name=name,
                keys=(settings,),
            )
        return super().__init_subclass__()

    def __init__(self, settings: BackendSettingsT) -> None:
        """Initialize the backend with the given settings."""
        self.settings = settings

    @contextmanager
    def using(self, settings: BackendSettingsT) -> Iterator[None]:
        """Temporarily use ``settings`` for this backend."""
        original = self.settings
        self.settings = settings
        try:
            yield
        finally:
            self.settings = original

    def setup(self) -> None:
        """Setup the backend for a new plot.

        The view itself is (re)created by subclasses before calling this method.
        ``clear`` comes before ``prepare`` because clearing may reset global
        settings along with the drawn elements (e.g. PyMOL's ``reinitialize``
        resets ``group_auto_mode`` and ``grid_mode``), which ``prepare`` then
        applies again.
        """
        self.clear()
        self.prepare()

    def prepare(self, *, preserve_model_count: bool = False) -> None:
        """Reset the per-complex state for plotting new elements.

        Parameters
        ----------
        preserve_model_count : bool = False
            Keep the current model counter, e.g. when appending to an existing
            plot instead of starting a new one.
        """
        self.models = {}
        if not preserve_model_count:
            self._model_count = 0
        self.residues = {}
        self.molecules = {}

    @abstractmethod
    def clear(self) -> None:
        """Remove all elements from the plot."""

    @abstractmethod
    def finalize(self) -> None:
        """Finalize the plot, e.g. zoom to the ligand."""

    def load_molecule(
        self, mol: "Molecule", component: Component, style: StyleT_contra
    ) -> None:
        """Load a molecule into the view with the given style."""
        pdb_block = Chem.MolToPDBBlock(mol, flavor=16 | 32)
        self.molecules[component] = mol
        self._load_pdb(pdb_block, component, style)

    @abstractmethod
    def _load_pdb(
        self, pdb_block: str, component: Component, style: StyleT_contra
    ) -> None:
        """Load a molecule from a PDB block into the view with the given style."""

    def show_residue(
        self,
        residue: "Residue",
        component: Component,
        style: StyleT_contra,
    ) -> None:
        """Show a residue on the plot."""
        resid = residue.resid
        self.residues[resid] = component
        if color_override := self.settings.color_overrides.get(resid):
            style = self._override_color(style, color_override)
        self._style_residue(self.models[component], resid, style)

    @abstractmethod
    def _override_color(self, style: StyleT_contra, color: str) -> StyleT_contra:  # type: ignore[misc]
        """Return a copy of ``style`` using ``color`` for the residue.

        The style type is contravariant because backends only consume it, but
        overriding a color still returns a style of the same type.
        """

    @abstractmethod
    def _style_residue(
        self, model_id: ModelT, resid: "ResidueId", style: StyleT_contra
    ) -> None:
        """Apply ``style`` to a single residue of a loaded model."""

    @abstractmethod
    def hide_hydrogens(self, component: Component, keep_indices: list[int]) -> None:
        """Hide non-polar hydrogens in the view."""

    @abstractmethod
    def add_interaction(
        self,
        interaction: str,
        distance: float,
        components: tuple[Component, Component],
        residues: tuple["ResidueId", "ResidueId"],
        atoms: tuple[int | tuple[int, ...], int | tuple[int, ...]],
    ) -> None:
        """Add an interaction to the plot."""

    @abstractmethod
    def save_png(self, path: str) -> None:
        """Saves the current state of the 3D viewer to a PNG."""


@dataclass
class Complex3DBaseGridBackendSettings(Complex3DBaseBackendSettings[StyleT]):
    __doc__ = (
        cast(str, Complex3DBaseBackendSettings.__doc__)
        + """\
    grid_color_unique: str | None
        Which color to use for residues that have interactions that are found in one
        complex but not the other. Use ``None`` to disable the color override.
    n_rows: int
        Number of rows in the grid.
    n_columns: int
        Number of columns in the grid.
    """
    )

    grid_color_unique: str | None = None
    n_rows: int = 1
    n_columns: int = 2


class Complex3DGridBackend(
    Complex3DBackend[BackendSettingsT, StyleT_contra, ModelT, InterfaceT],
    ABC,
    settings=None,
):
    """
    ABC for a 3D visualization backend that supports grid plotting through a
    ``compare`` method.
    """

    @abstractmethod
    def grid_setup(self) -> None:
        """Setup the backend for a new grid plot.

        Any grid settings that ``clear`` may reset must be applied after
        clearing the view.
        """

    @abstractmethod
    def grid_prepare(self, index: int) -> None:
        """Prepare the backend for plotting new elements in a grid.

        Parameters
        ----------
        index : int
            The index of the grid slot to prepare (filled in row-major order).
        """
