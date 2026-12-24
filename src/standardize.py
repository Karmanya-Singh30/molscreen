"""SMILES -> clean RDKit Mol. Returns (mol, None) or (None, reason)."""
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()
MAX_LEN = 500


def standardize(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "Empty input. Enter a SMILES string such as CCO."
    smiles = smiles.strip()
    if len(smiles) > MAX_LEN:
        return None, f"Input too long (over {MAX_LEN} characters)."
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "RDKit could not parse this SMILES. Check brackets, ring closures and valences."
    try:
        mol = _uncharger.uncharge(_chooser.choose(mol))
        Chem.SanitizeMol(mol)
    except Exception:
        return None, "Could not standardize this molecule."
    if mol.GetNumHeavyAtoms() < 1:
        return None, "Molecule has no heavy atoms."
    return mol, None


def fragment_count(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return len(Chem.GetMolFrags(mol)) if mol is not None else 0


def canonical(mol):
    return Chem.MolToSmiles(mol)
