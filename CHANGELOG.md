# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Fixed

- The `EdgeToFace` pi-stacking interaction (and `PiStacking`, which relies on it) could
  miss T-shaped contacts depending on which of the two residues was given as the ligand:
  the distance to the intersection of both ring planes was measured from a single point
  projected from the ligand ring's centroid, rather than from the point closest to each
  centroid. The reported `intersect_distance` was affected in the same way.

### Changed

### Deprecated

### Removed

## [2.2.3] - 2026-10-09

### Added

- Added `FragmentedResidueError` for when multiple residues share the
  same `ResidueId`.
- Added `OptionalException` base class to define the behaviour on specific runtime
  errors that may be ignored or handled by the user.

### Fixed

- `MoleculeStandardizer` now properly assigns each atom's hybridization.
- The HBond acceptor SMARTS patterns now exclude proline backbone nitrogens, and
  the implicit and explicit patterns are harmonized: the peptide nitrogen
  exclusion prefers degree over valence.
- Implicit HBond interactions no longer raise a `KeyError` for atoms with a
  hybridization other than SP, SP2 or SP3, and instead treats the interaction
  as invalid.
- Using `split_molecule` could swap atoms between the two output molecules if the
  components residues were ordered differently from the original molecule, typically
  when water molecules in multiple chains are present.
- The residue fragmentation that occurs when creating a `Molecule` no longer assigns a
  wrong hydrogen count to atoms at the cut peptide bonds when both residues are the same
  e.g. when splitting a di-Alanine.
- Fixed a bug in the `"queue"` parallel strategy where the pickling/unpickling of the
  RDKit molecules would silently redo the residue splitting without preserving the
  original `use_segid` flag.
- Fixed an issue in the `"queue"` parallel strategy where exceptions raised during
  trajectory iteration would silently crash the background task and hang the process
  indefinitely.
- 5 and 6-membered rings fused to a smaller ring are no longer excluded.
- Switched to SSSR ring-perception for more reliable ring size detection.

### Changed

- The `use_segid` option is now propagated through `Residue`,
  `split_mol_by_residues`, the template engines and `split_molecule`, so
  residues created from these code paths keep the correct chain identifier.

## [2.2.2] - 2026-09-19

### Fixed

- Using `split_molecule` could lead to indexing errors down the line (Issue #365).
  It now properly forwards the indices of the new parent molecules to the underlying
  residues, instead of reusing the indices inherited from the input molecule.

## [2.2.1] - 2026-07-27

### Added

- Logo (PR #359 by Anton Siomchen).
- Support for richer `in` checks on `IFP` object.

### Fixed

- Fixed the HBond acceptor SMARTS pattern to exclude backbone nitrogens from being
  considered as acceptors (Issue #358). While the previous pattern already excluded
  this case, it didn't take into account the fragmentation of the protein in residues
  performed by ProLIF internally, which modifies the environment of atoms involved in
  peptide bonds, thus leading to the nitrogen not matching the exclusion rule and
  passing as an acceptor.

## [2.2.0] - 2026-06-20

### Added

- Added `ignore` parameter in `Fingerprint` to ignore specific pairs of residues.
  Defaults to ignoring interactions of a residue with itself.
- Support for `ImplicitHBAcceptor` and `ImplicitHBDonor` interactions to calculate  
  hydrogen bond interactions with merely heavy atoms. This helps users to estimate 
  the hydrogen bond interactions for structures from PDB database or AI-driven
  methods (PR #284 with @yuyuan871111, PR #302). 
- Added a new `MoleculeStandardizer` to parse and correct the connectivity 
  of your topology easily with SMILES or CIF templates (PR #275 with @yuyuan871111,
  PR #302).

### Fixed

- Added a parameter `sanitize` for `Fingerprint.plot_3d` and `Complex3D.display`
  to sanitize the hydrogen-removed structures before visualization in 3D plot
  (Issue #304, PR #345 by @yuyuan871111).
- Removed charged atom from being considered for ionic and cation-pi interactions if it
  is bonded to an atom with opposite charge (PR #288 by @wenyan4work).

### Changed

- Simplified `Hydrophobic` SMARTS for readability, without changing the meaning.

## [2.1.0] - 2026-01-20

### Added

- Added a new `queue` parallelization strategy for trajectories, alongside the
  existing `chunk` strategy, and some simple heuristics to decide
  between the two. Users can also force the usage of one strategy or the other
  through the `parallel_strategy` parameter.
- Added `split_molecule` to split a molecule into components based on a predicate
  function.
- Added `select_over_trajectory` to easily make AtomGroup distance-based selections
  (including recursive selections) over the whole trajectory rather than just the first
  frame. This helps making optimised selections when a protein is highly flexible
  instead of using `protein and byres around X group ligand` with a very large X.
- Support for `WaterBridge` interactions (PR #229 with @talagayev).
- Refactored the `LigNetwork` plotting code (PR #268 by @nilay-v3rma).
- Type-checking and related pipelines:
  - `poe` pipeline using preconfigured `mypy` (PR #254 by @nilay-v3rma).
  - script for viewing current the progress on type hints (PR #257 by H-EKE).
  - type hints (PR #259 by @VAKozyrev, PR #263).
- Support for `FrameIteratorIndices` as trajectories in `fp.run` (PR #246 by @wehs7661).
- `LigNetwork` now optionally displays the percentage of interaction occurence when
  `show_interaction_data` is enabled. The type of data shown on both the label and
  hover title can be modified (PR #234 by @talagayev).
- `VdWContact` now accepts a `preset` parameter to easily use different van der Waals
  radii values: one of `mdanalysis` (default), `rdkit`, or `csd`. Documented in PR #253
  by @yuyuan871111.
- `IFP.interactions()` iterator that yields all interaction data for a given frame in
  a single flat structure. This makes iterating over the `fp.ifp` results a bit
  easier / less nested.
- `Complex3D` and `fp.plot_3d` now have access to `only_interacting` and
  `remove_hydrogens` parameters to control which residues and hydrogen atoms are
  displayed. Non-polar hydrogen atoms that aren't involved in interactions are now
  hidden by default.
- `LigNetwork.save_png` to save the displayed plot to a PNG file through JavaScript
  (Issue #163).
- `Complex3D.save_png` to save the displayed plot to a PNG file through JavaScript.
- `fp.plot_3d` and `fp.plot_lignetwork` now return the underlying `LigNetwork` or
  `Complex3D` object which has been enhanced with rich display functionality. From the
  user's perspective, nothing changes apart from being able to do
  `view = fp.plot_*(...); view.save_png()` to display a popup window for saving the
  image.
- `cleanup_substructures` parameter now accessible in `mol2_supplier` to skip
  sanitization based on atom types.
- `sanitize` parameter now available for the `mol2_supplier` and `sdf_supplier` classes.
- `ruff` linter and formatter.
- `uv` and `poethepoet` for running local and automated CI pipelines. 

### Fixed

- `ResidueGroup` resnumbers are now declared as uint32 instead of uint16 (PR #315,
  Issue #313).
- SMARTS pattern for `Hydrophobic` were not matching as expected due to the presence of
  explicit hydrogens in the molecules. The SMARTS have been rewritten to account for
  this.
- ProLIF can now use the segment number as a `ResidueId` chain. This should help with
  solvated systems that may reuse the same resname, resnumber and chain and were using
  the segment number/identifier to distinguish them in the topology file.
- Sorting `ResidueId` objects where a subset of residues had no chain was raising a
  `TypeError`, it will now put cases without a chain first (PR #235 by @amorehead).
- `display_residues` was sanitizing each residue while preparing them for display, which
  could make debugging faulty molecules difficult. This is now disabled.
- Deprecation warnings

### Changed

- For trajectory analysis, unless a number of jobs is specified through `n_jobs`
  in `Fingerprint.run`, ProLIF will now use up to a maximum of 10 processes instead of
  all available cores. The cap can be modified through the `PROLIF_MAX_N_JOBS`
  environment variable.
- `Fingerprint.run` now exposes a `parallel_strategy` parameter (`chunk`, `queue`, or
  `None`).
- Unpin the `numpy` version (PR #306 by @maabuu).
- `Hydrophobic` SMARTS pattern now excludes all carbon linked to
  nitrogen/oxygen/fluoride from being hydrophobic, previous versions were allowing such
  carbons if they were aromatic.
- `HBond` SMARTS patterns now removes charged aromatic nitrogen, triazolium, and
  guanidine/anidine-like from acceptors, and enables the charged nitrogen from
  histidine as donor.
- Strip whitespaces in `ResidueId` name and chain.
- Improved parsing for less standard residue names in `ResidueId`.

## [2.0.3] - 2024-03-10

### Fixed

- The SMARTS pattern for halogen bond acceptors was not allowing carbonyles and other
  groups with double bonds to match (PR #190 by @asiomchen).

## [2.0.2] - 2024-03-01

Maintenance update:

### Added

- `PROLIF_N_JOBS` environment variable to control multiprocessing during the
  documentation build.

### Changed

- Updated CI pipelines to test on Python 3.8, 3.10 and 3.12.

### Fixed

- Packaging maintenance to fix the `tests/` directory being included as a module rather
  than as plain data files. This could interfere with `pytest` during test collection
  in other packages.


## [2.0.1] - 2023-10-11

### Added

- In `Complex3D` you can now use the `compare` method to display two 3D structures side
  by side.

### Fixed

- The barcode plot would display artifacts due to downsampling in the underlying
  matplotlib `imshow` call when generating the plot for large fingerprints.
  Interpolation has been disabled to address the issue.
- The barcode plot would skip labelling the second residue on the Y axis.
- Parsing residue names/number was broken for TIP3 water molecules and others.


## [2.0.0.post1] - 2023-09-13

This is a post-release to fix releases not containing the complete test suite.


## [2.0.0.post0] - 2023-09-13

This is a post-release to fix an issue with the conda build not being able to run the
tests.


## [2.0.0] - 2023-09-03

### Added
- Added a `display_residues` function to quickly visualize the residues in a `Molecule`
  object.
- Added a `Complex3D` class for plotting interactions in 3D. Added the corresponding
  `Fingerprint.plot_3d` method to generate the plot directly from an FP object.
- Added a `Barcode` class for plotting interactions. Added the corresponding
  `Fingerprint.plot_barcode` method to generate the plot directly from an FP object.
- Added a `count` argument in `Fingerprint`. If `count=True`, enumerates all groups of
  atoms that satisfy interaction constraints (instead of stopping at the first one),
  allowing users to generate a count-fingerprint. The `Fingerprint.to_dataframe` method
  has been modified accordingly, and a `Fingerprint.to_countvectors` method has been
  added to generate a list of RDKit's `UIntSparseIntVect` from the count-fingerprint.
  The visualisation scripts have been updated to display the occurence with the shortest
  distance when a count-fingerprint is being used.
- Added a `parameters` argument in `Fingerprint` to easily update the parameters used
  by an interaction, instead of defining a new interaction class (Issue #118).
- Added new abstract interaction classes `SingleAngle` and `DoubleAngle` to more easily
  create custom interactions.
- Added the `vdwradii` parameter to the `VdWContact` interaction class to update the
  radii it uses.
- Added the `Fingerprint.plot_lignetwork` method to generate a `LigNetwork` plot directly.
- Added `LigNetwork.from_fingerprint` to generate the ligplot from a `Fingerprint`
  instance. Added a `display_all` parameter for displaying all interactions instead
  of only the shortest one for a given pair of residues. Added `use_coordinates` and
  `flatten_coordinates` to control how the ligand structure is displayed.
- Added support for displaying peptides with the `LigNetwork`.
- Added `Fingerprint.metadata` to generate a dictionary containing metadata about
  interactions between two residues. Replaces `Fingerprint.bitvector_atoms`.
- Added a `vicinity_cutoff` parameter in `Fingerprint` to control the distance cutoff
  used to automatically restrict the IFP calculation to residues within the specified
  range of the ligand.
- Added a `metadata` method to the base `Interaction` class to easily generate metadata
  for custom interactions.
- Added an `Interaction.invert_class` classmethod to easily invert the role of the
  ligand and protein residues in an interaction, e.g. to create a donor class from an
  acceptor class.

### Changed
- The tutorials have been overhauled and should now be much easier to navigate.
- The multiprocessing and pickling backends have been switched to `multiprocess` and
  `dill` respectively, and the parallel implementation has been improved. Users should
  now be able to define custom interactions in Jupyter notebooks, IPython and so on
  without any issue (Issue #117, Issue #86).
- The `LigNetwork` plot now displays the distance for each interaction on mouse hover.
- Changed the format of the `Fingerprint.ifp` attribute to be a dictionary indexed by
  frame/structure index. The values are custom `IFP` dictionaries that can be more
  easily indexed by using residue identifier strings (e.g. `ALA216.A`) rather than
  `ResidueId` objects. Each entry contains complete interaction metadata instead of just
  atom indices.
- All interaction classes now return more complete details about the interaction (e.g.
  distances, angles, atom indices in the residue and parent molecule).
- Changed the default color for `VanDerWaals` interactions in the builtin plots.
- Converting the IFP to a dataframe with atom indices has been optimized and now runs
  about 5 times faster (Issue #112, PR #113 by @ReneHamburger1993). *Note: discarded*
  *by the subsequent updates to the codebase which removed the ability to have*
  *atom indices in the dataframe.*
- Various changes related to packaging, code formatting, linting and CI pipelines
  (PR #114).

### Fixed
- Fixed pickling properties on RDKit molecules for Windows.

### Removed
- Removed the `return_atoms` argument in `Fingerprint.to_dataframe`. Users should
  directly use `Fingerprint.ifp` instead (the documentation's tutorials have been
  updated accordingly).
- Removed the `Fingerprint.bitvector_atoms` method, replaced by `Fingerprint.metadata`.
- Removed the `__wrapped__` attribute on interaction methods that are available
  from the `Fingerprint` object. These methods now accept a `metadata` parameter
  instead.
- Removed `LigNetwork.from_ifp` in favor of `LigNetwork.from_fingerprint`.
- Removed the `match3D` parameter in `LigNetwork`. Replaced by `use_coordinates` and
  `flatten_coordinates` to give users more control and allow them to provide their own
  2D coordinates.


## [1.1.0] - 2022-11-18

### Added
- `Fingerprint.run` now has a `converter_kwargs` parameter that can pass kwargs to the
  underlying RDKitConverter from MDAnalysis (Issue #57).
- Formatting with `black`.

### Changed
- The SMARTS for the following groups have been updated to a more accurate definition
  (Issue #68, PR #73 by @DrrDom, and PR #84):
  - Hydrophobic: excluded F, Cl, tetracoordinated C and S, C connected to N, O or F.
  - HBond donor: exclude charged O, S and charged aromatic N, only accept nitrogen
    that is in valence 3 or ammonium
  - HBond acceptor: exclude amides and some amines, exclude biaryl ethers and alkoxy
    oxygen from esters, include some aromatic oxygen and nitrogen,
  - Anion: include resonance forms of carboxylic, sulfonic and phosphorus acids,
  - Cation: include amidine and guanidine,
  - Metal ligand: exclude amides and some amines.
- The Pi stacking interactions have been changed for a more accurate implementation
  (PR #97, PR #98).
- The Van der Waals contact has been added to the default interactions, and the `tolerance`
  parameter has been set to 0. 
- The `pdbqt_supplier` will not add explicit hydrogen atoms anymore, to avoid detecting
  hydrogen bonds with "random" hydrogens that weren't in the PDBQT file (PR #99).
- When using the `pdbqt_supplier`, irrelevant warnings and logs have been disabled (PR #99).
- Updated the minimal RDKit version to `2021.03.1`
  
### Fixed
- Dead link in the quickstart notebook for the MDAnalysis quickstart (PR #75, @radifar).
- The `pdbqt_supplier` now correctly preserves hydrogens from the input PDBQT file (PR #99).
- If no interaction was detected, `to_dataframe` would error without giving a helpful message. It
  now returns a dataframe with the correct number of frames in the index and no column.


## [1.0.0] - 2022-06-07

### Added
- Support for multiprocessing, enabled by default (Issue #46). The number of processes can
  be controlled through `n_jobs` in `fp.run` and `fp.run_from_iterable`.
- New interaction: van der Waals contact, based on the sum of vdW radii of two atoms.
- Saving/loading the fingerprint object as a pickle with `fp.to_pickle` and
  `Fingerprint.from_pickle` (Issue #40).

### Changed
- Molecule suppliers can now be indexed, reused and can return their length, instead of
  being single-use generators.

### Fixed
- ProLIF can now be installed through pip and conda (Issue #6).
- If no interaction is detected in the first frame, `to_dataframe` will not complain about
  a `KeyError` anymore (Issue #44).
- When creating a `plf.Fingerprint`, unknown interactions will no longer fail silently.


## [0.3.4] - 2021-09-28

### Added
- Added our J. Cheminformatics article to the citation page of the documentation and the
  `CITATION.cff` file. 

### Changed
- Improved the documentation on how to properly restrict interactions to ignore the
  protein backbone (Issue #22), how to fix the empty dataframe issue when no bond
  information is present in the PDB file (Issue #15), how to save the LigNetwork diagram
  (Issue #21), and some clarifications on using `fp.generate`

### Fixed
- Mixing residue type with interaction type in the interactive legend of the LigNetwork
  would incorrectly display/hide some residues on the canvas (#PR 23)
- MOL2 files starting with a comment (`#`) would lead to an error


## [0.3.3] - 2021-06-11

### Changed
- Custom interactions must return three values: a boolean for the interaction,
  and the indices of residue atoms responsible for the interaction

### Fixed
- Custom interactions that only returned a single value instead of three would
  raise an uninformative error message


## [0.3.2] - 2021-06-11

### Added
- LigNetwork: an interaction diagram with atomistic details for the ligand and
  residue-level details for the protein, fully interactive in a browser/notebook, inspired
  from LigPlot (PR #19)
- `fp.generate`: a method to get the IFP between two `prolif.Molecule` objects (PR #19)

### Changed
- Default residue name and number: `UNK` and `0` are now the default values if `None` or
  `''` is given
- The Hydrophobic interaction now uses `+0` (no charge) instead of `!$([+{1-},-{1-}])`
  (not negatively or positively charged) for part of its SMARTS pattern (PR #19)
- Moved the `return_atoms` parameter from the `run` methods to `to_dataframe` to avoid
  recalculating the IFP if one wants to display it with atomic details (PR #19)
- Changed the values returned by `fp.bitvector_atoms`: the atom indices have been
  separated in two lists, one for the ligand and one for the protein (PR #19)

### Fixed
- Residues with a resnumber of `0` are not converted to `None` anymore (Issue #13)
- Fingerprint instantiated with an unknown interaction name will now raise a `NameError`


## [0.3.1] - 2021-02-02

### Added
- Integration with Zenodo to automatically generate a DOI for new releases
- Citation page
- Docking section in the Quickstart notebook (Issue #11)
- PDBQT, MOL2 and SDF molecule suppliers to make it easier for users to use docking
  results as input (Issue #11)
- `Molecule.from_rdkit` classmethod to easily prepare RDKit molecules for ProLIF

### Changed
- The visualisation notebook now displays the protein with py3Dmol. Some examples for
  creating and displaying a graph from the interaction dataframe have been added
- Updated the installation instructions to show how to install a specific release
- The previous repr method of `ResidueId` was easy to confuse with a string, especially
  when trying to access the `Fingerprint.ifp` results by string. The new repr method is
  now more explicit.
- Added the `Fingerprint.run_from_iterable` method, which uses the new supplier functions
  to quickly generate a fingerprint.
- Sorted the output of `Fingerprint.list_available`

### Fixed
- `Fingerprint.to_dataframe` is now much faster (Issue #7)
- `ResidueId.from_string` method now supports 1-letter and 2-letter codes for RNA/DNA
  (Issue #8)


## [0.3.0] - 2020-12-23

### Added
- Reading input directly from RDKit Mol as well as MDAnalysis AtomGroup objects
- Proper documentation and tests
- CI through GitHub Actions
- Publishing to PyPI triggered by GitHub releases

### Changed
- All the API and the underlying code have been modified
- Repository has been moved from GitHub user @cbouy to organisation @chemosim-lab

### Removed
- Custom MOL2 file reader
- Command-line interface

### Fixed
- Interactions not detected properly


## [0.2.1] - 2019-10-02

Base version for this changelog
