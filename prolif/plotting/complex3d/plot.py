"""
Plot interactions in 3D --- :mod:`prolif.plotting.complex3d`
============================================================

.. versionadded:: 2.0.0

.. autoclass:: Complex3D
   :members:

.. autofunction:: get_3d_plot_backend

"""

from __future__ import annotations

from collections import defaultdict
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Self,
    TypeAlias,
    TypeVar,
    cast,
    overload,
)

from prolif.exceptions import RunRequiredError
from prolif.plotting.complex3d.base import (
    Complex3DBackend,
    Complex3DBaseBackendSettings,
    Complex3DGridBackend,
    available_backends,
    get_3d_plot_backend,
)
from prolif.plotting.utils import metadata_iterator
from prolif.residue import ResidueId
from prolif.utils import get_residues_near_ligand

if TYPE_CHECKING:
    import py3Dmol

    from prolif.fingerprint import Fingerprint
    from prolif.ifp import IFP
    from prolif.molecule import Molecule
    from prolif.plotting.complex3d.py3dmol_backend import Py3DmolSettings
    from prolif.plotting.complex3d.pymol_backend import PyMOLScreenshot, PyMOLSettings
    from prolif.typeshed import Component, InteractionMetadata

BackendSettingsT = TypeVar("BackendSettingsT", bound=Complex3DBaseBackendSettings)
InterfaceT = TypeVar("InterfaceT")

if TYPE_CHECKING:
    Complex3DBackendSettings: TypeAlias = (
        Literal["py3dmol", "pymol"]
        | Py3DmolSettings
        | PyMOLSettings
        | str
        | Complex3DBaseBackendSettings
    )
else:
    # Importing the backend modules eagerly would require their optional
    # dependencies, so the runtime alias only knows about the base settings class.
    Complex3DBackendSettings: TypeAlias = str | Complex3DBaseBackendSettings


class Complex3D(Generic[BackendSettingsT, InterfaceT]):
    """Creates a 3D plot of interactions.

    Parameters
    ----------
    ifp : IFP
        The interaction dictionary for a single frame.
    lig_mol : Molecule
        The ligand molecule to display.
    prot_mol : Molecule
        The protein molecule to display.
    water_mol : Molecule | None
        Additional molecule (e.g. waters) to display.
    backend_settings: Complex3DBackendSettings
        The backend or backend settings to use. If a string is provided, the
        relevant backend is used with default settings. If a
        :class:`prolif.plotting.complex3d.base.Complex3DBaseBackendSettings` object
        is provided, this will be used instead.

    .. versionchanged:: 2.1.0
        Added ``water_mol`` parameter to the constructor to display waters
        involved in WaterBridge interactions. Added ``save_png`` method to save the
        current state of the 3D viewer to a PNG. Added ``remove_hydrogens`` parameter
        to the ``display`` and ``compare`` methods to remove non-polar hydrogens that
        aren't involved in an interaction. Added ``only_interacting`` parameter to the
        ``display`` and ``compare`` methods to show all protein residues in the
        vicinity of the ligand, or only the ones participating in an interaction.

    .. versionchanged:: 3.0.0
        Added support for multiple backends (``py3dmol`` and ``pymol``) and moved
        most options to the ``backend_settings`` object (accessible through
        :attr:`backend`'s :attr:`settings`).
    """

    @overload
    def __init__(  # type: ignore[no-any-unimported]
        self: "Complex3D[Py3DmolSettings, py3Dmol.view]",
        ifp: "IFP",
        lig_mol: "Molecule",
        prot_mol: "Molecule",
        water_mol: "Molecule | None",
        backend_settings: Literal["py3dmol"] | Py3DmolSettings,
    ) -> None: ...
    @overload
    def __init__(
        self: "Complex3D[PyMOLSettings, PyMOLScreenshot]",
        ifp: "IFP",
        lig_mol: "Molecule",
        prot_mol: "Molecule",
        water_mol: "Molecule | None",
        backend_settings: Literal["pymol"] | PyMOLSettings,
    ) -> None: ...
    @overload
    def __init__(
        self: "Complex3D[Complex3DBaseBackendSettings, Any]",
        ifp: "IFP",
        lig_mol: "Molecule",
        prot_mol: "Molecule",
        water_mol: "Molecule | None",
        backend_settings: str | Complex3DBaseBackendSettings,
    ) -> None: ...
    def __init__(
        self,
        ifp: "IFP",
        lig_mol: "Molecule",
        prot_mol: "Molecule",
        water_mol: "Molecule | None" = None,
        backend_settings: "Complex3DBackendSettings" = "py3dmol",
    ) -> None:
        self.backend = cast(
            Complex3DBackend[BackendSettingsT, Any, Any, InterfaceT],
            get_3d_plot_backend(backend_settings),
        )
        self.ifp = ifp
        self.lig_mol = lig_mol
        self.prot_mol = prot_mol
        self.water_mol = water_mol
        # Snapshot of the rendered view, kept on each object even when another
        # complex's backend rendered it (see ``compare``/``add``).
        self.interface: InterfaceT | None = None

    @classmethod
    def from_fingerprint(
        cls,
        fp: "Fingerprint",
        lig_mol: "Molecule",
        prot_mol: "Molecule",
        water_mol: "Molecule | None" = None,
        *,
        frame: int,
        backend_settings: "Complex3DBackendSettings" = "py3dmol",
    ) -> Self:
        """Creates a 3D plot of interactions.

        Parameters
        ----------
        fp : prolif.fingerprint.Fingerprint
            The fingerprint object already executed using one of the ``run`` or
            ``run_from_iterable`` methods.
        frame : int
            The frame number chosen to select which interactions are going to be
            displayed.
        lig_mol : Molecule
            The ligand molecule to display.
        prot_mol : Molecule
            The protein molecule to display.
        water_mol : Molecule | None
            Additional molecule (e.g. waters) to display.
        backend_settings: Complex3DBackendSettings
            The backend or backend settings to use. If a string is provided, the
            relevant backend is used with default settings. If a
            :class:`prolif.plotting.complex3d.base.Complex3DBaseBackendSettings` object
            is provided, this will be used instead.
        """
        if not hasattr(fp, "ifp"):
            raise RunRequiredError(
                "Please run the fingerprint analysis before attempting to display"
                " results.",
            )
        ifp = fp.ifp[frame]
        return cls(ifp, lig_mol, prot_mol, water_mol, backend_settings=backend_settings)

    def display(
        self,
        display_all: bool = False,
        only_interacting: bool = True,
        remove_hydrogens: "bool | Component" = True,
    ) -> Self:
        """Display the complex in 3D.

        Parameters
        ----------
        display_all : bool = False
            Display all occurences for a given pair of residues and interaction, or only
            the shortest one. Not relevant if ``count=False`` in the ``Fingerprint``
            object.
        only_interacting : bool = True
            Whether to show all protein residues in the vicinity of the ligand, or
            only the ones participating in an interaction.
        remove_hydrogens: bool | Literal["ligand", "protein", "water"] = True
            Whether to remove non-polar hydrogens (unless they are involved in an
            interaction).

        .. versionchanged:: 2.1.0
            Added ``only_interacting=True`` and ``remove_hydrogens=True`` parameters.
            Non-polar hydrogen atoms that aren't involved in interactions are now
            hidden. Added support for waters involved in WaterBridge interactions.
            Added support for multiple backends.

        .. versionchanged:: 2.2.0
            Added ``sanitize`` parameter to allow sanitization of the RDKit
            molecules used for visualization, which can help avoid unkekulization
            issues when using the coordinates of the molecule directly.

        .. versionchanged:: 3.0.0
            Removed ``sanitize`` parameter as unrequired following the backend changes.

        """
        # setup view parameters
        self.backend.setup()

        # plot
        self._populate_view(
            self.backend,
            display_all=display_all,
            only_interacting=only_interacting,
            remove_hydrogens=remove_hydrogens,
        )
        self._snapshot_interface()
        return self

    def compare(
        self,
        *others: "Complex3D",
        display_all: bool = False,
        only_interacting: bool = True,
        remove_hydrogens: "bool | Component" = True,
    ) -> Self:
        """Displays the initial complex side-by-side with a second one for easier
        comparison.

        Parameters
        ----------
        *others: Complex3D
            Other ``Complex3D`` object(s) to compare to.
        display_all : bool = False
            Display all occurences for a given pair of residues and interaction, or only
            the shortest one. Not relevant if ``count=False`` in the ``Fingerprint``
            object.
        only_interacting : bool = True
            Whether to show all protein residues in the vicinity of the ligand, or
            only the ones participating in an interaction.
        remove_hydrogens: bool | Literal["ligand", "protein", "water"] = True
            Whether to remove non-polar hydrogens (unless they are involved in an
            interaction).

        .. versionadded:: 2.0.1

        .. versionchanged:: 2.1.0
            Added ``only_interacting=True`` and ``remove_hydrogens=True`` parameters.
            Non-polar hydrogen atoms that aren't involved in interactions are now
            hidden. Added support for waters involved in WaterBridge interactions.

        """
        supported = ", ".join(available_backends(grid=True))
        backend = self.backend
        if not isinstance(backend, Complex3DGridBackend):
            raise TypeError(
                "The backend for this complex does not support grid plots, please use "
                f"a compatible backend instead: {supported}.",
            )
        if not all(isinstance(other.backend, type(backend)) for other in others):
            raise TypeError("The backend for all complexes must be the same")

        complexes = cast(tuple[Complex3D, ...], (self, *others))
        # configure view parameters
        backend.grid_setup()
        interactions = [
            {
                (resid[1], i)
                for resid, interactions in c.ifp.items()
                for i in interactions
            }
            for c in complexes
        ]
        # get residues with interactions specific to each complex
        unique = [
            i1.difference(set().union(*(i2 for i2 in interactions if i2 is not i1)))
            for i1 in interactions
        ]
        # make corresponding color overrides for each complex
        highlights = [
            {i[0]: color for i in u} if (color := settings.grid_color_unique) else {}
            for u, settings in zip(
                unique,
                (c.backend.settings for c in complexes),
                strict=True,
            )
        ]

        # render every complex through the same backend, swapping in the
        # settings of the complex being rendered
        for index, (complex_, highlight) in enumerate(
            zip(complexes, highlights, strict=True)
        ):
            settings = complex_.backend.settings
            with (
                backend.using(settings),
                settings.overrides(
                    color_overrides=settings.color_overrides | highlight,
                ),
            ):
                backend.grid_prepare(index)
                complex_._populate_view(
                    backend,
                    display_all=display_all,
                    only_interacting=only_interacting,
                    remove_hydrogens=remove_hydrogens,
                )

        self._snapshot_interface(*others)
        return self

    def add(
        self,
        other: "Complex3D",
        *,
        display_all: bool = False,
        only_interacting: bool = True,
        remove_hydrogens: "bool | Component" = True,
    ) -> Self:
        """Add another ``Complex3D`` object to the current plot.

        Parameters
        ----------
        other: Complex3D
            Other ``Complex3D`` object to add to the plot.
        display_all : bool = False
            Display all occurences for a given pair of residues and interaction, or only
            the shortest one. Not relevant if ``count=False`` in the ``Fingerprint``
            object.
        only_interacting : bool = True
            Whether to show all protein residues in the vicinity of the ligand, or
            only the ones participating in an interaction.
        remove_hydrogens: bool | Literal["ligand", "protein", "water"] = True
            Whether to remove non-polar hydrogens (unless they are involved in an
            interaction).

        .. versionadded:: 2.1.0

        """
        if not isinstance(other.backend, type(self.backend)):
            raise TypeError("The backend for all complexes must be the same")

        if not self.interface:
            self.display(
                display_all=display_all,
                only_interacting=only_interacting,
                remove_hydrogens=remove_hydrogens,
            )

        # append to the current plot using the settings of the added complex
        with self.backend.using(other.backend.settings):
            self.backend.prepare(preserve_model_count=True)
            other._populate_view(
                self.backend,
                display_all=display_all,
                only_interacting=only_interacting,
                remove_hydrogens=remove_hydrogens,
            )

        self._snapshot_interface(other)
        return self

    def _populate_view(
        self,
        backend: Complex3DBackend[Any, Any, Any, Any],
        *,
        display_all: bool = False,
        only_interacting: bool = True,
        remove_hydrogens: "bool | Component" = True,
    ) -> None:
        settings = backend.settings
        # load molecules
        backend.load_molecule(
            self.lig_mol,
            "ligand",
            settings.peptide_style
            if self.lig_mol.n_residues >= settings.peptide_threshold
            else settings.ligand_style,
        )
        backend.load_molecule(self.prot_mol, "protein", settings.protein_style)
        if self.water_mol:
            backend.load_molecule(self.water_mol, "water", settings.residues_style)

        interacting_atoms: dict[Component, set[int]] = defaultdict(set)
        # show all interacting residues
        for (lresid, presid), interactions in self.ifp.items():
            lres = self.lig_mol[lresid]
            pres = self.prot_mol[presid]
            # set model ids for reusing later
            for res, component, style in [
                (lres, "ligand", settings.ligand_style),
                (pres, "protein", settings.residues_style),
            ]:
                if res.resid not in backend.residues:
                    backend.show_residue(res, component, style)  # type:ignore[arg-type]
            for interaction, metadata_tuple in interactions.items():
                # whether to display all interactions or only the one with the shortest
                # distance
                for metadata in metadata_iterator(metadata_tuple, display_all):
                    # record indices of atoms interacting
                    interacting_atoms["ligand"].update(
                        metadata["parent_indices"]["ligand"]
                    )
                    interacting_atoms["protein"].update(
                        metadata["parent_indices"]["protein"]
                    )
                    if interaction in settings.bridged_interactions and self.water_mol:
                        for wresid in metadata["water_residues"]:
                            interacting_atoms["water"].update(
                                metadata["parent_indices"][
                                    settings.bridged_interactions[interaction]
                                ]
                            )
                            wres = self.water_mol[wresid]
                            if wresid not in backend.residues:
                                backend.show_residue(
                                    wres, "water", settings.residues_style
                                )
                        # show cylinders for WaterBridge
                        distances = [d for d in metadata if d.startswith("distance_")]
                        for distlabel in distances:
                            _, src, dest = distlabel.split("_")
                            src_component, res1, atoms1 = self._bridge_endpoint(
                                metadata,
                                src,
                                interaction,
                                ligand_resid=lresid,
                                protein_resid=presid,
                                settings=settings,
                            )
                            dest_component, res2, atoms2 = self._bridge_endpoint(
                                metadata,
                                dest,
                                interaction,
                                ligand_resid=lresid,
                                protein_resid=presid,
                                settings=settings,
                            )
                            backend.add_interaction(
                                interaction,
                                distance=metadata[distlabel],
                                components=(src_component, dest_component),
                                residues=(res1, res2),
                                atoms=(atoms1, atoms2),
                            )

                    else:
                        # get coordinates for both points of the interaction
                        atoms1 = (
                            metadata["parent_indices"]["ligand"]
                            if interaction in settings.ligand_ring_interactions
                            else metadata["parent_indices"]["ligand"][
                                settings.ligand_displayed_atoms.get(interaction, 0)
                            ]
                        )
                        atoms2 = (
                            metadata["parent_indices"]["protein"]
                            if interaction in settings.protein_ring_interactions
                            else metadata["parent_indices"]["protein"][
                                settings.protein_displayed_atoms.get(interaction, 0)
                            ]
                        )
                        # add interaction line
                        dist = metadata.get("distance", float("nan"))
                        backend.add_interaction(
                            interaction,
                            distance=dist,
                            components=("ligand", "protein"),
                            residues=(lresid, presid),
                            atoms=(atoms1, atoms2),
                        )

        # show "protein" residues that are close to the "ligand"
        if not only_interacting:
            self._show_unpaired_residues(backend, self.prot_mol, "protein")
            if self.water_mol:
                self._show_unpaired_residues(backend, self.water_mol, "water")

        # hide non-polar hydrogens (except if they are involved in an interaction)
        if remove_hydrogens:
            self._hide_hydrogens(backend, remove_hydrogens, interacting_atoms)

        backend.finalize()

    @staticmethod
    def _bridge_endpoint(
        metadata: "InteractionMetadata",
        label: str,
        interaction: str,
        *,
        ligand_resid: ResidueId,
        protein_resid: ResidueId,
        settings: Complex3DBaseBackendSettings,
    ) -> tuple["Component", ResidueId, int]:
        """Resolve one end of a water bridge to its component, residue and atom."""
        if label == "ligand":
            return (
                "ligand",
                ligand_resid,
                metadata["parent_indices"]["ligand"][
                    settings.ligand_displayed_atoms.get(interaction, 0)
                ],
            )
        if label == "protein":
            return (
                "protein",
                protein_resid,
                metadata["parent_indices"]["protein"][
                    settings.protein_displayed_atoms.get(interaction, 0)
                ],
            )
        return (
            "water",
            ResidueId.from_string(label),
            metadata["parent_indices"][settings.bridged_interactions[interaction]][
                settings.protein_displayed_atoms.get(interaction, 0)
            ],
        )

    def _show_unpaired_residues(
        self,
        backend: Complex3DBackend[Any, Any, Any, Any],
        mol: "Molecule",
        component: "Component",
    ) -> None:
        pocket_residues = get_residues_near_ligand(self.lig_mol, mol)
        unpaired_residues = set(pocket_residues).difference(backend.residues)
        for resid in unpaired_residues:
            res = mol[resid]
            backend.show_residue(res, component, backend.settings.residues_style)

    def _hide_hydrogens(
        self,
        backend: Complex3DBackend[Any, Any, Any, Any],
        remove_hydrogens: bool | Literal["ligand", "protein", "water"],
        interacting_atoms: dict["Component", set[int]],
    ) -> None:
        to_hide: list[tuple["Component", "Molecule"]] = []
        if remove_hydrogens in {"ligand", True}:
            to_hide.append(("ligand", self.lig_mol))
        if remove_hydrogens in {"protein", True}:
            to_hide.append(("protein", self.prot_mol))
        if remove_hydrogens in {"water", True} and self.water_mol:
            # keep all hydrogens in interacting water molecules
            interacting_waters = {
                ResidueId.from_atom(self.water_mol.GetAtomWithIdx(i))
                for i in interacting_atoms["water"]
            }
            keep_indices: list[int] = [
                atom.GetIdx()
                for atom in self.water_mol.GetAtoms()
                if atom.GetAtomicNum() == 1
                and ResidueId.from_atom(atom) in interacting_waters
            ]
            backend.hide_hydrogens("water", keep_indices)

        for component, mol in to_hide:
            keep_indices = [
                index
                for index in interacting_atoms[component]
                if mol.GetAtomWithIdx(index).GetAtomicNum() == 1
            ]
            backend.hide_hydrogens(component, keep_indices)

    def _snapshot_interface(self, *others: "Complex3D") -> None:
        """Store the rendered view on this complex and any plotted alongside it.

        ``compare`` and ``add`` render other complexes through ``self.backend``,
        so each object needs its own snapshot of the resulting view to be able
        to display or save it.
        """
        interface = self.backend.interface
        for complex_ in (self, *others):
            complex_.interface = interface
            # keep save_png's delegation to the backend consistent with the
            # snapshot, even when another object's backend rendered the view
            complex_.backend.interface = interface

    def save_png(self, name: str = "prolif-3d.png") -> None:
        """Saves the current state of the 3D viewer to a PNG.

        .. versionadded:: 2.1.0
        """
        # `_snapshot_interface` keeps the snapshot and the backend's interface
        # in sync, including when another complex's backend rendered the view.
        if self.interface is None or self.backend.interface is None:
            raise ValueError(
                "View not initialized, did you call `display`/`compare` first?",
            )
        self.backend.save_png(name)

    def _repr_html_(self) -> str | None:
        if self.interface and hasattr(self.interface, "_repr_html_"):
            return self.interface._repr_html_()  # type: ignore[no-any-return]
        return None
