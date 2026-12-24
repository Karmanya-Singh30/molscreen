"""Lipinski rule of five and Veber rules. HBA = N+O count (Lipinski's original definition)."""
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


def druglike(mol):
    mw, logp = Descriptors.MolWt(mol), Descriptors.MolLogP(mol)
    hbd, hba = Lipinski.NumHDonors(mol), Descriptors.NOCount(mol)
    rot, tpsa = rdMolDescriptors.CalcNumRotatableBonds(mol), rdMolDescriptors.CalcTPSA(mol)
    lip = {"MW <= 500": (mw <= 500, round(mw, 1)), "logP <= 5": (logp <= 5, round(logp, 2)),
           "HBD <= 5": (hbd <= 5, hbd), "HBA (N+O) <= 10": (hba <= 10, hba)}
    veb = {"Rotatable bonds <= 10": (rot <= 10, rot), "TPSA <= 140": (tpsa <= 140, round(tpsa, 1))}
    return {"lipinski": lip, "veber": veb,
            "lipinski_violations": sum(not ok for ok, _ in lip.values()),
            "veber_pass": all(ok for ok, _ in veb.values())}
