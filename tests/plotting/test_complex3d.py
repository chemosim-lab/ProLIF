import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from operator import itemgetter
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, TypeAlias, cast

import MDAnalysis as mda
import numpy as np
import pytest

import prolif as plf
from prolif.exceptions import RunRequiredError
from prolif.ifp import IFP
from prolif.plotting.complex3d import Complex3D
from prolif.plotting.complex3d.base import (
    _RING_SYSTEMS,
    Complex3DBaseGridBackendSettings,
)
from prolif.plotting.complex3d.py3dmol_backend import Py3DmolSettings
from prolif.plotting.complex3d.pymol_backend import PyMOLSettings
from prolif.residue import ResidueId
from prolif.typeshed import InteractionMetadata

_RING_INTERACTIONS = {*_RING_SYSTEMS, "PiCation", "CationPi"}

_RANK_RE = re.compile(r"rank (\d+)")
_CYLINDER_RE = re.compile(
    r'^\{"start": \{"x": (?P<sx>[^,]+), "y": (?P<sy>[^,]+), "z": (?P<sz>[^}]+)\}, '
    r'"end": \{"x": (?P<ex>[^,]+), "y": (?P<ey>[^,]+), "z": (?P<ez>[^}]+)\}',
)
_LABEL_RE = re.compile(r"addLabel\('(?P<interaction>[^:']+): ")


@dataclass(frozen=True)
class RenderedInteraction:
    """An interaction as actually passed to a backend for rendering."""

    interaction: str
    ligand_atoms: tuple[int, ...]
    protein_atoms: tuple[int, ...]


class BackendCase(ABC):
    """A backend under test: its settings factory and output observables.

    Output is read from the backend's current window: for PyMOL, the commands
    emitted since the last ``reinitialize`` (sent by ``clear()`` at the start of
    every ``display()``/``compare()``); for py3dmol, the html of the current
    interface.
    """

    name: ClassVar[str]
    interaction_pattern: ClassVar[re.Pattern[str]]
    residue_pattern: ClassVar[re.Pattern[str]]
    hydrogen_marker: ClassVar[str]
    water_marker: ClassVar[str]

    @abstractmethod
    def make_settings(self) -> Py3DmolSettings | PyMOLSettings:
        """Returns fresh settings for a new plot."""

    @abstractmethod
    def output(self, view: Complex3D) -> str:
        """Returns everything the backend rendered in its current window."""

    @abstractmethod
    def rendered(self, view: Complex3D) -> list[RenderedInteraction]:
        """Returns the interactions rendered in the current window, with their
        exact atoms. Interactions that can't be mapped back to single atoms
        (e.g. ring centroids) are skipped."""

    @abstractmethod
    def assert_png_saved(
        self,
        view: Complex3D,
        path: Path,
        stdout: str,
    ) -> None:
        """Checks that the last ``save_png`` call reached the backend."""

    def count_rendered(self, view: Complex3D) -> int:
        """Returns the number of interactions rendered in the current window."""
        return len(self.interaction_pattern.findall(self.output(view)))

    def residue_style_count(self, view: Complex3D) -> int:
        """Returns the number of residues individually styled in the current
        window."""
        return len(self.residue_pattern.findall(self.output(view)))


class Py3DmolCase(BackendCase):
    """py3DMol case: the observable is the html of the current interface."""

    name = "py3dmol"
    interaction_pattern = re.compile(r"addCylinder\(")
    residue_pattern = re.compile(r'setStyle\(\{"chain": ')
    hydrogen_marker = '"elem": "H"'
    water_marker = (
        'setStyle({"chain": "X", "resn": "TIP3", "resi": 83},{"stick": {}},true)'
    )

    def make_settings(self) -> Py3DmolSettings:
        return Py3DmolSettings()

    def output(self, view: Complex3D) -> str:
        interface = view.interface
        assert interface is not None
        return cast(str, interface._make_html())

    def rendered(self, view: Complex3D) -> list[RenderedInteraction]:
        entries: list[RenderedInteraction] = []
        ligand_coords = _atom_coords(view.lig_mol)
        protein_coords = _atom_coords(view.prot_mol)
        for chunk in self.output(view).split("addCylinder(")[1:]:
            cylinder = _CYLINDER_RE.match(chunk)
            label = _LABEL_RE.search(chunk)
            if cylinder is None or label is None:
                continue
            start = np.array(
                [
                    float(cylinder["sx"]),
                    float(cylinder["sy"]),
                    float(cylinder["sz"]),
                ],
            )
            end = np.array(
                [
                    float(cylinder["ex"]),
                    float(cylinder["ey"]),
                    float(cylinder["ez"]),
                ],
            )
            ligand_atom = _find_atom(ligand_coords, start)
            protein_atom = _find_atom(protein_coords, end)
            if ligand_atom is None or protein_atom is None:
                # e.g. ring centroids: no single atom to map the endpoint back to
                continue
            entries.append(
                RenderedInteraction(
                    interaction=label["interaction"],
                    ligand_atoms=(ligand_atom,),
                    protein_atoms=(protein_atom,),
                ),
            )
        return entries

    def assert_png_saved(
        self,
        view: Complex3D,  # noqa: ARG002
        path: Path,
        stdout: str,
    ) -> None:
        # save_png() downloads the screenshot through javascript: the requested
        # filename is part of the displayed script
        assert str(path) in stdout


class PyMOLCase(BackendCase):
    """PyMOL case: the observable is the command stream sent to the handler."""

    name = "pymol"
    # `distance complex.interactions.<interaction>.<resids>.<atoms>, <sel1>,
    # <sel2>, mode=4`
    interaction_pattern = re.compile(
        r"^distance complex\.interactions\.(?P<interaction>\w+)\.[^,]+, "
        r"(?P<ligand>[^,]+), (?P<protein>[^,]+), mode=4$",
        re.MULTILINE,
    )
    residue_pattern = re.compile(
        r"^show \w+, %complex\.\w+ and chain ",
        re.MULTILINE,
    )
    hydrogen_marker = "elem H"
    water_marker = (
        "show stick, %complex.water and chain X and resid 83 and resname TIP3"
    )

    def __init__(self) -> None:
        self.commands: list[str] = []

    def make_settings(self) -> PyMOLSettings:
        return PyMOLSettings(handler=self.commands.append)

    def output(self, view: Complex3D) -> str:  # noqa: ARG002
        # only the commands sent since the last reinitialize are part of the
        # current view: clear() reinitializes the session at the start of every
        # display()/compare(), and add() extends the current view instead
        last_clear = max(
            (i for i, line in enumerate(self.commands) if line == "reinitialize"),
            default=-1,
        )
        return "\n".join(self.commands[last_clear + 1 :])

    def rendered(self, view: Complex3D) -> list[RenderedInteraction]:
        return [
            RenderedInteraction(
                interaction=match["interaction"],
                ligand_atoms=tuple(
                    int(rank) for rank in _RANK_RE.findall(match["ligand"])
                ),
                protein_atoms=tuple(
                    int(rank) for rank in _RANK_RE.findall(match["protein"])
                ),
            )
            for match in self.interaction_pattern.finditer(self.output(view))
        ]

    def assert_png_saved(
        self,
        view: Complex3D,
        path: Path,
        stdout: str,  # noqa: ARG002
    ) -> None:
        output = self.output(view)
        # wait for the pending commands to be processed, then take the screenshot
        assert "cmd.sync(timeout=2.0)" in output
        assert f"png {path}" in output


@pytest.fixture(params=[Py3DmolCase, PyMOLCase], ids=lambda cls: cls.name)
def case(request: pytest.FixtureRequest) -> BackendCase:
    case_cls: type[BackendCase] = request.param
    return case_cls()


def _atom_coords(mol: Any) -> np.ndarray:
    conf = mol.GetConformer()
    positions = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    return np.array([[pos.x, pos.y, pos.z] for pos in positions])


def _find_atom(coords: np.ndarray, point: np.ndarray) -> int | None:
    distances = np.linalg.norm(coords - point, axis=1)
    index = int(np.argmin(distances))
    return index if distances[index] < 1e-4 else None


FpMols: TypeAlias = tuple[plf.Fingerprint, plf.Molecule, plf.Molecule]


class IfpCounts(NamedTuple):
    """Expected number of interactions rendered for a given frame.

    Attributes
    ----------
    groups : int
        One per residue pair + interaction: what ``display_all=False``
        renders (the shortest occurrence only).
    entries : int
        One per occurrence of a residue pair + interaction: what
        ``display_all=True`` renders.
    """

    groups: int
    entries: int


def _ifp_counts(ifp: IFP) -> IfpCounts:
    """Returns the expected :class:`IfpCounts` for ``ifp``."""
    return IfpCounts(
        groups=sum(len(interactions) for interactions in ifp.values()),
        entries=sum(
            len(metadata_tuple)
            for interactions in ifp.values()
            for metadata_tuple in interactions.values()
        ),
    )


def _rendered_pair_atoms(
    case: BackendCase,
    view: Complex3D,
    interaction: str,
    lresid: ResidueId,
    presid: ResidueId,
) -> set[tuple[int, int]]:
    """Atom pairs rendered for one residue pair + interaction."""
    atoms: set[tuple[int, int]] = set()
    for entry in case.rendered(view):
        if entry.interaction != interaction:
            continue
        if len(entry.ligand_atoms) != 1 or len(entry.protein_atoms) != 1:
            continue
        lidx, pidx = entry.ligand_atoms[0], entry.protein_atoms[0]
        if (
            ResidueId.from_atom(view.lig_mol.GetAtomWithIdx(lidx)) == lresid
            and ResidueId.from_atom(view.prot_mol.GetAtomWithIdx(pidx)) == presid
        ):
            atoms.add((lidx, pidx))
    return atoms


@dataclass
class _UnregisteredSettings(Complex3DBaseGridBackendSettings[dict[str, dict]]):
    """Settings for a backend that was never registered."""

    ligand_style: dict[str, dict] = field(default_factory=dict)
    residues_style: dict[str, dict] = field(default_factory=dict)
    protein_style: dict[str, dict] = field(default_factory=dict)
    peptide_style: dict[str, dict] = field(default_factory=dict)
    interaction_style: dict[str, Any] = field(default_factory=dict)


class TestComplex3D:
    @pytest.fixture(scope="class")
    def simple_fp(self) -> plf.Fingerprint:
        return plf.Fingerprint(count=False)

    @pytest.fixture(scope="class")
    def count_fp(self) -> plf.Fingerprint:
        return plf.Fingerprint(count=True)

    @pytest.fixture(scope="class", params=["simple_fp", "count_fp"])
    def fp(self, request: pytest.FixtureRequest) -> plf.Fingerprint:
        return cast(plf.Fingerprint, request.getfixturevalue(request.param))

    def execute_fp(self, fp: plf.Fingerprint) -> FpMols:
        u = mda.Universe(plf.datafiles.TOP, plf.datafiles.TRAJ)
        lig = u.select_atoms("resname LIG")
        prot = u.select_atoms("protein and byres around 6.5 group ligand", ligand=lig)
        fp.run(u.trajectory[0:2], lig, prot)
        lig_mol = plf.Molecule.from_mda(lig)
        prot_mol = plf.Molecule.from_mda(prot)
        return fp, lig_mol, prot_mol

    def execute_fp_ppi(self, fp: plf.Fingerprint) -> FpMols:
        u = mda.Universe(plf.datafiles.TOP, plf.datafiles.TRAJ)
        chainA = u.select_atoms("protein and segid A")
        chainB = u.select_atoms("protein and segid B")
        fp.run(u.trajectory[0:2], chainA, chainB)
        chainA_mol = plf.Molecule.from_mda(chainA)
        chainB_mol = plf.Molecule.from_mda(chainB)
        return fp, chainA_mol, chainB_mol

    @pytest.fixture(scope="class", params=["execute_fp", "execute_fp_ppi"])
    def fp_mols(self, fp: plf.Fingerprint, request: pytest.FixtureRequest) -> FpMols:
        return cast(
            FpMols,
            getattr(self, request.param)(fp),
        )

    @pytest.fixture(scope="class")
    def count_fp_results(
        self,
    ) -> FpMols:
        """A count=True fingerprint with its own instance (ligand-protein)."""
        return self.execute_fp(plf.Fingerprint(count=True))

    @pytest.fixture
    def plot_3d(self, case: BackendCase, fp_mols: FpMols) -> Complex3D:
        fp, lig_mol, prot_mol = fp_mols
        return Complex3D.from_fingerprint(
            fp,
            lig_mol,
            prot_mol,
            frame=0,
            backend_settings=case.make_settings(),
        )

    def test_integration_display_single(
        self, case: BackendCase, plot_3d: Complex3D, fp_mols: FpMols
    ) -> None:
        fp, _, _ = fp_mols
        view = plot_3d.display(display_all=False)
        assert view.interface
        assert case.count_rendered(view) == _ifp_counts(fp.ifp[0]).groups

    def test_integration_display_all(
        self, case: BackendCase, plot_3d: Complex3D, fp_mols: FpMols
    ) -> None:
        fp, _, _ = fp_mols
        view = plot_3d.display(display_all=True)
        assert view.interface
        assert case.count_rendered(view) == _ifp_counts(fp.ifp[0]).entries

    def test_display_all_passes_all_atom_sets_to_backend(
        self,
        case: BackendCase,
        count_fp_results: FpMols,
    ) -> None:
        fp, lig_mol, prot_mol = count_fp_results
        ifp = fp.ifp[0]
        # a residue pair with several occurrences of the same non-ring interaction
        (lresid, presid), interaction = next(
            (pair, name)
            for pair, interactions in ifp.items()
            for name, metadata_tuple in interactions.items()
            if len(metadata_tuple) > 1 and name not in _RING_INTERACTIONS
        )
        metadata_tuple = ifp[lresid, presid][interaction]
        settings = case.make_settings()
        ligand_atom = settings.ligand_displayed_atoms.get(interaction, 0)
        protein_atom = settings.protein_displayed_atoms.get(interaction, 0)

        def displayed_atoms(meta: InteractionMetadata) -> tuple[int, int]:
            return (
                meta["parent_indices"]["ligand"][ligand_atom],
                meta["parent_indices"]["protein"][protein_atom],
            )

        shortest = {displayed_atoms(min(metadata_tuple, key=itemgetter("distance")))}
        every = {displayed_atoms(meta) for meta in metadata_tuple}
        # the two modes must render different atoms for that pair + interaction
        assert shortest < every

        plot = Complex3D.from_fingerprint(
            fp,
            lig_mol,
            prot_mol,
            frame=0,
            backend_settings=case.make_settings(),
        )
        counts = _ifp_counts(ifp)

        plot.display(display_all=False)
        rendered = _rendered_pair_atoms(case, plot, interaction, lresid, presid)
        assert rendered == shortest
        assert case.count_rendered(plot) == counts.groups

        plot.display(display_all=True)
        rendered = _rendered_pair_atoms(case, plot, interaction, lresid, presid)
        assert rendered == every
        assert case.count_rendered(plot) == counts.entries

    def test_integration_compare(
        self, case: BackendCase, plot_3d: Complex3D, fp_mols: FpMols
    ) -> None:
        fp, lig_mol, prot_mol = fp_mols
        other = Complex3D.from_fingerprint(
            fp,
            lig_mol,
            prot_mol,
            frame=1,
            backend_settings=case.make_settings(),
        )
        groups = _ifp_counts(fp.ifp[0]).groups + _ifp_counts(fp.ifp[1]).groups
        view = plot_3d.compare(other)
        assert view.interface
        assert case.count_rendered(view) == groups

    def test_compare_self(
        self, case: BackendCase, plot_3d: Complex3D, fp_mols: FpMols
    ) -> None:
        fp, _, _ = fp_mols
        groups = _ifp_counts(fp.ifp[0]).groups
        view = plot_3d.compare(plot_3d)
        assert view.interface
        assert case.count_rendered(view) == 2 * groups

    def test_compare_three_distinct(
        self,
        case: BackendCase,
        count_fp_results: FpMols,
    ) -> None:
        fp, lig_mol, prot_mol = count_fp_results
        groups0 = _ifp_counts(fp.ifp[0]).groups
        groups1 = _ifp_counts(fp.ifp[1]).groups
        plots = [
            Complex3D.from_fingerprint(
                fp,
                lig_mol,
                prot_mol,
                frame=frame,
                backend_settings=replace(
                    case.make_settings(),
                    n_rows=1,
                    n_columns=3,
                ),
            )
            for frame in (0, 1, 0)
        ]
        view = plots[0].compare(plots[1], plots[2])
        assert view.interface
        assert case.count_rendered(view) == 2 * groups0 + groups1

    def test_compare_uses_grid_layout_of_first_plot(
        self,
        case: BackendCase,
        count_fp_results: FpMols,
    ) -> None:
        fp, lig_mol, prot_mol = count_fp_results
        groups0 = _ifp_counts(fp.ifp[0]).groups
        groups1 = _ifp_counts(fp.ifp[1]).groups
        # the other plots keep the default 1x2 layout: cells must still be
        # placed in the 1x3 grid created by the first plot
        plots = [
            Complex3D.from_fingerprint(
                fp,
                lig_mol,
                prot_mol,
                frame=frame,
                backend_settings=(
                    replace(case.make_settings(), n_rows=1, n_columns=3)
                    if index == 0
                    else case.make_settings()
                ),
            )
            for index, frame in enumerate((0, 1, 0))
        ]
        view = plots[0].compare(plots[1], plots[2])
        assert view.interface
        assert case.count_rendered(view) == 2 * groups0 + groups1

    def test_add(
        self,
        case: BackendCase,
        count_fp_results: FpMols,
    ) -> None:
        fp, lig_mol, prot_mol = count_fp_results
        groups1 = _ifp_counts(fp.ifp[1]).groups
        first = Complex3D.from_fingerprint(
            fp, lig_mol, prot_mol, frame=0, backend_settings=case.make_settings()
        )
        second = Complex3D.from_fingerprint(
            fp, lig_mol, prot_mol, frame=1, backend_settings=case.make_settings()
        )
        first.display()
        first.add(second)
        assert first.interface is not None
        assert case.count_rendered(first) == (_ifp_counts(fp.ifp[0]).groups + groups1)
        assert first.interface is second.interface

    def test_fp_plot_3d(self, case: BackendCase, fp_mols: FpMols) -> None:
        fp, lig_mol, prot_mol = fp_mols
        view = fp.plot_3d(
            lig_mol,
            prot_mol,
            frame=0,
            display_all=fp.count,
            backend_settings=case.make_settings(),
        )
        assert view.interface
        counts = _ifp_counts(fp.ifp[0])
        expected = counts.entries if fp.count else counts.groups
        assert case.count_rendered(view) == expected

    def test_water(
        self,
        case: BackendCase,
        water_mols: tuple[plf.Molecule, plf.Molecule, plf.Molecule],
    ) -> None:
        ligand, protein, water = water_mols
        fp = plf.Fingerprint(
            ["HBDonor", "WaterBridge"],
            parameters={"WaterBridge": {"water": water, "order": 2}},
        )
        fp.run_from_iterable([ligand], protein, n_jobs=1)
        view = fp.plot_3d(
            ligand,
            protein,
            water,
            frame=0,
            backend_settings=case.make_settings(),
        )
        output = case.output(view)
        assert "WaterBridge" in output
        assert case.water_marker in output

    def test_only_interacting(self, case: BackendCase, plot_3d: Complex3D) -> None:
        plot_3d.display(only_interacting=True)
        interacting = case.residue_style_count(plot_3d)
        plot_3d.display(only_interacting=False)
        pocket = case.residue_style_count(plot_3d)
        assert interacting > 0
        assert pocket > interacting

    def test_remove_hydrogens(self, case: BackendCase, plot_3d: Complex3D) -> None:
        plot_3d.display(remove_hydrogens=True)
        assert case.hydrogen_marker in case.output(plot_3d)
        plot_3d.display(remove_hydrogens=False)
        assert case.hydrogen_marker not in case.output(plot_3d)

    def test_save_png(
        self,
        case: BackendCase,
        plot_3d: Complex3D,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        plot_3d.display()
        path = tmp_path / "screenshot.png"
        plot_3d.save_png(str(path))
        case.assert_png_saved(plot_3d, path, capsys.readouterr().out)

    def test_from_fingerprint_raises_not_executed(
        self, ligand_mol: plf.Molecule, protein_mol: plf.Molecule
    ) -> None:
        fp = plf.Fingerprint()
        with pytest.raises(
            RunRequiredError,
            match="Please run the fingerprint analysis before attempting to display"
            " results",
        ):
            Complex3D.from_fingerprint(fp, ligand_mol, protein_mol, frame=0)

    def test_unknown_backend_raises(
        self, ligand_mol: plf.Molecule, protein_mol: plf.Molecule
    ) -> None:
        with pytest.raises(ValueError, match="Unknown backend 'nonexistent'"):
            Complex3D(
                IFP(),
                ligand_mol,
                protein_mol,
                None,
                backend_settings="nonexistent",
            )

    def test_unregistered_settings_raises(
        self, ligand_mol: plf.Molecule, protein_mol: plf.Molecule
    ) -> None:
        with pytest.raises(ValueError, match="No backend matches the settings class"):
            Complex3D(
                IFP(),
                ligand_mol,
                protein_mol,
                None,
                backend_settings=_UnregisteredSettings(),
            )

    def test_compare_mismatched_backends_raises(
        self, ligand_mol: plf.Molecule, protein_mol: plf.Molecule
    ) -> None:
        first = Complex3D(
            IFP(),
            ligand_mol,
            protein_mol,
            None,
            backend_settings=Py3DmolSettings(),
        )
        second = Complex3D(
            IFP(),
            ligand_mol,
            protein_mol,
            None,
            backend_settings=PyMOLSettings(handler=lambda _: None),
        )
        with pytest.raises(
            TypeError, match="backend for all complexes must be the same"
        ):
            first.compare(second)

    def test_save_png_before_display_raises(
        self, ligand_mol: plf.Molecule, protein_mol: plf.Molecule
    ) -> None:
        plot = Complex3D(
            IFP(),
            ligand_mol,
            protein_mol,
            None,
            backend_settings="py3dmol",
        )
        with pytest.raises(ValueError, match="View not initialized"):
            plot.save_png()

    def test_save_png_after_compare_self(
        self,
        case: BackendCase,
        count_fp_results: FpMols,
        tmp_path: Path,
    ) -> None:
        fp, lig_mol, prot_mol = count_fp_results
        plot = Complex3D.from_fingerprint(
            fp,
            lig_mol,
            prot_mol,
            frame=0,
            backend_settings=case.make_settings(),
        )
        plot.compare(plot)
        plot.save_png(str(tmp_path / "compare.png"))

    def test_save_png_after_compare_other(
        self,
        case: BackendCase,
        plot_3d: Complex3D,
        fp_mols: FpMols,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fp, lig_mol, prot_mol = fp_mols
        other = Complex3D.from_fingerprint(
            fp,
            lig_mol,
            prot_mol,
            frame=1,
            backend_settings=case.make_settings(),
        )
        plot_3d.compare(other)
        assert other.interface is plot_3d.interface
        path = tmp_path / "other.png"
        other.save_png(str(path))
        case.assert_png_saved(other, path, capsys.readouterr().out)

    def test_save_png_after_add(
        self,
        case: BackendCase,
        count_fp_results: FpMols,
        tmp_path: Path,
    ) -> None:
        fp, lig_mol, prot_mol = count_fp_results
        first = Complex3D.from_fingerprint(
            fp, lig_mol, prot_mol, frame=0, backend_settings=case.make_settings()
        )
        second = Complex3D.from_fingerprint(
            fp, lig_mol, prot_mol, frame=1, backend_settings=case.make_settings()
        )
        first.display()
        first.add(second)
        second.save_png(str(tmp_path / "added.png"))
