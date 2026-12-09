"""Runtime-discovered individual, executable descriptors.
The catalog consists of exact ids obtained from the installed featurizer
implementations. The agent cannot invent labels or numerical values.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Iterator


class PymatgenCompositionFeatures:
    """Formula-only statistics derived from pymatgen Composition/Element.

    These features are not oxidation-state assignments, electronic band edges,
    or predictions of solid-state properties. Missing elemental data result in
    NaN (and are recorded as None by FeatureCatalog.featurize).
    """

    # Stable, documented labels; the underlying element properties are always
    # sourced from the installed pymatgen, not from a hand-maintained table.
    LABELS = (
        'n_elements',
        'metal_atomic_fraction',
        'halogen_atomic_fraction',
        'mean_atomic_number',
        'mean_atomic_mass_amu',
        'mean_electronegativity_pauling',
        'range_electronegativity_pauling',
        'std_electronegativity_pauling',
        'mean_atomic_radius_ang',
        'range_atomic_radius_ang',
        'std_atomic_radius_ang',
        'mean_electron_affinity_ev',
        'range_electron_affinity_ev',
        'mean_first_ionization_energy_ev',
        'range_first_ionization_energy_ev',
    )

    def feature_labels(self):
        return list(self.LABELS)

    @staticmethod
    def _property(element, key):
        # pymatgen Element.ionization_energy is the FIRST ionization energy
        # as a scalar (eV), not a dict.  ionization_energies is a separate list.
        attribute = 'ionization_energy' if key == 'first_ionization_energy' else key
        try:
            raw = getattr(element, attribute, None)
            if raw is None:
                return float('nan')
            number = float(raw)
            return number if math.isfinite(number) else float('nan')
        except (AttributeError, TypeError, ValueError, OverflowError):
            # Missing/unavailable elemental metadata must not prevent unrelated
            # composition statistics (e.g. halogen fraction) from computing.
            return float('nan')

    @staticmethod
    def _stats(elements, fractions, property_name):
        values = [
            PymatgenCompositionFeatures._property(el, property_name)
            for el in elements
        ]
        if any(not math.isfinite(value) for value in values):
            return (float('nan'),) * 3
        mean = sum(frac * value for frac, value in zip(fractions, values))
        variance = sum(frac * (value - mean) ** 2 for frac, value in zip(fractions, values))
        return mean, max(values) - min(values), math.sqrt(max(variance, 0.0))

    def featurize(self, comp):
        # Normalize by atomic fractions to make descriptors invariant to
        # empirical-formula scaling, e.g. CsBr and Cs2Br2.
        if comp.num_atoms <= 0:
            raise ValueError('Non-positive total atom count')
        elements = list(comp.elements)
        fractions = [float(comp.get_atomic_fraction(el)) for el in elements]
        if any(f <= 0 or not math.isfinite(f) for f in fractions):
            raise ValueError('Non-positive/non-finite atomic fraction')

        en_mean, en_range, en_std = self._stats(elements, fractions, 'X')
        r_mean, r_range, r_std = self._stats(elements, fractions, 'atomic_radius')
        ea_mean, ea_range, _ = self._stats(elements, fractions, 'electron_affinity')
        ie_mean, ie_range, _ = self._stats(elements, fractions, 'first_ionization_energy')
        mass_mean, _, _ = self._stats(elements, fractions, 'atomic_mass')
        z_mean, _, _ = self._stats(elements, fractions, 'Z')

        values = {
            'n_elements': float(len(elements)),
            'metal_atomic_fraction': sum(
                x for el, x in zip(elements, fractions) if el.is_metal
            ),
            'halogen_atomic_fraction': sum(
                x for el, x in zip(elements, fractions) if el.is_halogen
            ),
            'mean_atomic_number': z_mean,
            'mean_atomic_mass_amu': mass_mean,
            'mean_electronegativity_pauling': en_mean,
            'range_electronegativity_pauling': en_range,
            'std_electronegativity_pauling': en_std,
            'mean_atomic_radius_ang': r_mean,
            'range_atomic_radius_ang': r_range,
            'std_atomic_radius_ang': r_std,
            'mean_electron_affinity_ev': ea_mean,
            'range_electron_affinity_ev': ea_range,
            'mean_first_ionization_energy_ev': ie_mean,
            'range_first_ionization_energy_ev': ie_range,
        }
        return [values[label] for label in self.LABELS]


@dataclass(frozen=True)
class FeatureSpec:
    feature_id: str
    feature_label: str
    group: str
    required_input: str
    description: str

    def as_dict(self) -> dict:
        return {
            'feature_id': self.feature_id, 'feature_label': self.feature_label,
            'group': self.group, 'required_input': self.required_input,
            'description': self.description,
        }


class FeatureCatalog:
    def __init__(self, specs: list[FeatureSpec], groups: dict[str, Any],
                 factories: dict[str, Callable[[], Any]], versions: dict[str, str]):
        keys = [s.feature_id for s in specs]
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate feature ID in runtime catalog')
        self.specs = {s.feature_id: s for s in specs}
        self.groups = groups
        self.factories = factories
        self.versions = versions

    @classmethod
    def discover(cls, *, include_structure: bool = True, include_molecular: bool = True,
                 include_pymatgen: bool = True):
        specs = []
        groups = {}
        factories = {}
        versions = {}

        try:
            import matminer
            from matminer.featurizers.composition import (
                ElementProperty, Stoichiometry, ValenceOrbital, BandCenter,
                AtomicOrbitals, TMetalFraction
            )
            versions['matminer'] = getattr(matminer, '__version__', 'unknown')
            recipes = {
                'magpie': lambda: ElementProperty.from_preset('magpie'),
                #'stoichiometry': Stoichiometry,
                'valence': ValenceOrbital,
                'bandcenter': BandCenter,
                'atomic_orbitals': AtomicOrbitals,
                'transition_metal': TMetalFraction,
            }
            if include_structure:
                from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
                recipes.update({'density': DensityFeatures, 'symmetry': GlobalSymmetryFeatures})
            for group, factory in recipes.items():
                try:
                    instance = factory()
                    labels = list(instance.feature_labels())
                    if group == "symmetry":
                        skip_labels = {"crystal_system", "point_group"}
                        labels = [lab for lab in labels if lab not in skip_labels]
                    if group == "atomic_orbitals":
                        skip_atomic_orbitals = {"HOMO_energy", "LUMO_energy","HOMO_LUMO_gap"}
                        labels = [lab for lab in labels if lab not in skip_atomic_orbitals]
                except Exception as exc:
                    # A version-incompatible featurizer is not advertised as executable.
                    groups[group] = {'error': f'{type(exc).__name__}: {exc}'}
                    continue
                required = 'structure_path' if group in ('density', 'symmetry') else 'formula'
                factories[group] = factory
                groups[group] = {'required_input': required, 'n_features': len(labels)}
                for label in labels:
                    text = str(label)
                    specs.append(FeatureSpec(
                        feature_id=f'{group}::{text}', feature_label=text, group=group,
                        required_input=required,
                        description=f'{group} computational descriptor: {text}'))


        except ImportError:
            versions['matminer'] = 'unavailable'

        try:
            import pymatgen
            from pymatgen.core import Composition
            from importlib.metadata import version, PackageNotFoundError
            try:
                versions['pymatgen'] = version('pymatgen')
            except PackageNotFoundError:
                versions['pymatgen'] = getattr(pymatgen, '__version__', 'unknown')
            if include_pymatgen:
                factory = PymatgenCompositionFeatures
                labels = factory().feature_labels()
                factories['pymatgen'] = factory
                groups['pymatgen'] = {'required_input': 'formula', 'n_features': len(labels)}
                for label in labels:
                    specs.append(FeatureSpec(
                        feature_id=f'pymatgen::{label}',
                        feature_label=label,
                        group='pymatgen',
                        required_input='formula',
                        description=f'Pymatgen formula-derived composition statistic: {label}',
                    ))
        except ImportError:
            versions['pymatgen'] = 'unavailable'
            if include_pymatgen:
                groups['pymatgen'] = {'error': 'pymatgen is unavailable'}

        if include_molecular:
            try:
                from rdkit import rdBase
                from rdkit.Chem import Descriptors
                versions['rdkit'] = rdBase.rdkitVersion
                # RDKit computes the exact named descriptor from _descList.
                descs = dict(Descriptors._descList)
                factories['rdkit'] = lambda: descs
                groups['rdkit'] = {'required_input': 'organic_smiles', 'n_features': len(descs)}
                for name in descs:
                    specs.append(FeatureSpec(
                        f'rdkit::{name}', name, 'rdkit', 'organic_smiles',
                        f'RDKit molecular graph descriptor: {name}'
                    ))
            except ImportError:
                versions['rdkit'] = 'unavailable'

        return cls(specs, groups, factories, versions)

    def snapshot(self) -> dict:
        return {
            'versions': self.versions,
            'groups': self.groups,
            'features': [s.as_dict() for s in self.specs.values()]
        }

    def validate_ids(self, requested: list[str]) -> tuple[list[str], list[str]]:
        valid = []
        invalid = []
        seen = set()
        for fid in requested:
            if fid in seen:
                continue
            seen.add(fid)
            if fid in self.specs:
                valid.append(fid)
            else:
                invalid.append(fid)
        return valid, invalid

    def featurize(self, rows: list[dict], feature_ids: list[str], *,
                  strict_lead_free=True) -> tuple[list[dict], list[dict]]:
        """Compute only selected columns. Missing/failed values become None.
        A missing CIF or SMILES is not imputed by invention. Malformed composition,
        unexpected Pb, invalid structure or molecule is logged per sample.
        """
        valid, invalid = self.validate_ids(feature_ids)
        if invalid:
            raise ValueError(f'Unknown feature IDs: {invalid}')

        groups_to_features = {}
        for fid in valid:
            spec = self.specs[fid]
            groups_to_features.setdefault(spec.group, []).append(spec)
        instances = {}
        for group in groups_to_features:
            instances[group] = self.factories[group]()

        output = []
        failures = []
        for row_number, row in enumerate(rows):
            sample_id = str(row.get('sample_id') or row_number)
            result = {'sample_id': sample_id}
            for fid in valid:
                result[fid] = None

            # Verify every sample's formula before even molecule-only calculations.
            # Prevents bypassing the lead-free scope by selecting only RDKit inputs.
            if strict_lead_free:
                formula = str(row.get('formula') or '')
                if not formula.strip():
                    for fid in valid:
                        failures.append({
                            'sample_id': sample_id, 'feature_id': fid,
                            'error': 'Missing formula for lead-free validation'
                        })
                    output.append(result)
                    continue
                try:
                    from pymatgen.core import Composition
                    contains_pb = any(el.symbol == 'Pb' for el in Composition(formula).elements)
                except ImportError:
                    # Conservative fallback when testing standalone RDKit features.
                    contains_pb = bool(re.search(r'Pb(?=\d|[A-Z]|$|[()])', formula))
                except Exception as exc:
                    for fid in valid:
                        failures.append({
                            'sample_id': sample_id, 'feature_id': fid,
                            'error': f'Invalid formula: {exc}'
                        })
                    output.append(result)
                    continue
                if contains_pb:
                    for fid in valid:
                        failures.append({
                            'sample_id': sample_id, 'feature_id': fid,
                            'error': 'Lead-containing composition rejected'
                        })
                    output.append(result)
                    continue

            obj_cache = {}

            def get_input(required):
                if required in obj_cache:
                    return obj_cache[required]
                if required == 'formula':
                    from pymatgen.core import Composition
                    val = row.get('formula')
                    if val is None or not str(val).strip():
                        raise ValueError('Missing formula')
                    comp = Composition(str(val))
                    if strict_lead_free and any(el.symbol == 'Pb' for el in comp.elements):
                        raise ValueError('Lead-containing composition rejected')
                    obj_cache[required] = comp
                elif required == 'structure_path':
                    from pymatgen.core import Structure
                    path = row.get('structure_path')
                    if path is None or not str(path).strip():
                        raise ValueError('Missing structure_path')
                    struct = Structure.from_file(str(path))
                    if strict_lead_free and any(el.symbol == 'Pb' for el in struct.composition.elements):
                        raise ValueError('Pb-containing structure rejected')
                    obj_cache[required] = struct
                elif required == 'organic_smiles':
                    from rdkit import Chem
                    smiles = row.get('organic_smiles')
                    if smiles is None or not str(smiles).strip():
                        raise ValueError('Missing organic_smiles')
                    mol = Chem.MolFromSmiles(str(smiles))
                    if mol is None:
                        raise ValueError('Invalid SMILES')
                    obj_cache[required] = mol
                else:
                    raise ValueError(f'Unknown input kind: {required}')
                return obj_cache[required]

            for group, features in groups_to_features.items():
                try:
                    required = features[0].required_input
                    obj = get_input(required)
                    if group == 'rdkit':
                        descs = instances[group]
                        for spec in features:
                            try:
                                value = descs[spec.feature_label](obj)
                                if value is not None and math.isfinite(float(value)):
                                    result[spec.feature_id] = float(value)
                                else:
                                    raise ValueError('Non-finite molecular feature')
                            except Exception as exc:
                                failures.append({
                                    'sample_id': sample_id, 'feature_id': spec.feature_id,
                                    'error': f'{type(exc).__name__}: {exc}'
                                })
                        continue
                    # Matminer and PymatgenCompositionFeatures instances expose
                    # feature_labels() and featurize(obj).
                    instance = instances[group]
                    labels = list(instance.feature_labels())
                    values = instance.featurize(obj)
                    if len(labels) != len(values):
                        raise ValueError('Inconsistent feature_labels and values')
                    as_lookup = dict(zip(labels, values))
                    for spec in features:
                        try:
                            value = float(as_lookup[spec.feature_label])
                            if not math.isfinite(value):
                                raise ValueError('Nonfinite')
                            result[spec.feature_id] = value
                        except Exception as exc:
                            failures.append({
                                'sample_id': sample_id, 'feature_id': spec.feature_id,
                                'error': f'{type(exc).__name__}: {exc}'
                            })
                except Exception as exc:
                    for spec in features:
                        failures.append({
                            'sample_id': sample_id, 'feature_id': spec.feature_id,
                            'error': f'{type(exc).__name__}: {exc}'
                        })
            output.append(result)
        return output, failures
