import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

# Kyte-Doolittle hydrophobicity scale (used for SAP score)
_KD = {
    'ALA':  1.8, 'ARG': -4.5, 'ASN': -3.5, 'ASP': -3.5, 'CYS':  2.5,
    'GLN': -3.5, 'GLU': -3.5, 'GLY': -0.4, 'HIS': -3.2, 'ILE':  4.5,
    'LEU':  3.8, 'LYS': -3.9, 'MET':  1.9, 'PHE':  2.8, 'PRO': -1.6,
    'SER': -0.8, 'THR': -0.7, 'TRP': -0.9, 'TYR': -1.3, 'VAL':  4.2,
}

# Reference maximum SASA per residue type in an extended GXG context (Å²)
# Tien et al. 2013 (theoretical values)
_MAX_SASA = {
    'ALA': 129, 'ARG': 274, 'ASN': 195, 'ASP': 193, 'CYS': 167,
    'GLN': 225, 'GLU': 223, 'GLY': 104, 'HIS': 224, 'ILE': 197,
    'LEU': 201, 'LYS': 236, 'MET': 224, 'PHE': 240, 'PRO': 159,
    'SER': 155, 'THR': 172, 'TRP': 285, 'TYR': 263, 'VAL': 174,
}

# Atom names considered as H-bond donors / acceptors (heavy-atom criterion)
_DONORS    = {'N', 'NH1', 'NH2', 'NZ', 'NE', 'NE1', 'NE2', 'ND1', 'ND2',
              'OG', 'OG1', 'OH', 'SG'}
_ACCEPTORS = {'O', 'OD1', 'OD2', 'OE1', 'OE2', 'OXT',
              'OG', 'OG1', 'OH', 'SD', 'ND1', 'NE2'}

_HBOND_CUTOFF = 3.5   # Å  (heavy-atom donor–acceptor distance)


def calculate_open_metrics(pdb_path: str, binder_chain_id: str = "B",
                           target_chain_id: str = "A") -> dict:
    """
    Compute interface metrics for a binder–target complex.

    Returns
    -------
    buried_surface_area_A2        – BSA = SASA_binder + SASA_target - SASA_complex
    contact_molecular_surface_A2  – CMS = BSA / 2  (Chothia & Janin definition)
    interface_contact_count       – heavy-atom pairs across interface within 4 Å
    ddG_estimated_kcal_mol        – empirical estimate: −0.025 × BSA (kcal/mol)
    sap_score                     – surface hydrophobicity of isolated binder
                                    (Lauer et al. 2012: Σ KD_i × fSASA_i for KD>0)
    hbond_count                   – interface H-bonds (donor–acceptor pairs < 3.5 Å)
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("complex", pdb_path)
    mdl = structure[0]
    sr  = ShrakeRupley()

    # ── SASA calculations ────────────────────────────────────────────────────
    sr.compute(mdl, level="M")
    sasa_complex = mdl.sasa

    sr.compute(mdl[binder_chain_id], level="C")
    sasa_binder = mdl[binder_chain_id].sasa

    sr.compute(mdl[target_chain_id], level="C")
    sasa_target = mdl[target_chain_id].sasa

    buried_surface_area       = (sasa_binder + sasa_target) - sasa_complex
    contact_molecular_surface = buried_surface_area / 2.0
    ddg                       = -0.025 * buried_surface_area   # kcal/mol

    # ── Interface contact count (heavy atoms, < 4 Å) ─────────────────────────
    b_heavy = [a for a in mdl[binder_chain_id].get_atoms() if a.element != 'H']
    t_heavy = [a for a in mdl[target_chain_id].get_atoms() if a.element != 'H']

    interface_contacts = sum(
        1 for b in b_heavy for t in t_heavy
        if np.linalg.norm(b.coord - t.coord) < 4.0
    )

    # ── SAP score (binder surface hydrophobicity) ─────────────────────────────
    # Compute per-residue SASA of the isolated binder chain
    sr.compute(mdl[binder_chain_id], level="R")
    sap_score = 0.0
    for res in mdl[binder_chain_id]:
        kd = _KD.get(res.resname, 0.0)
        if kd <= 0.0:
            continue
        max_sasa = _MAX_SASA.get(res.resname, 200.0)
        sap_score += kd * (res.sasa / max_sasa)

    # ── Interface hydrogen bonds (heavy-atom donor–acceptor, < 3.5 Å) ────────
    b_polar = [a for a in mdl[binder_chain_id].get_atoms()
               if a.name in (_DONORS | _ACCEPTORS)]
    t_polar = [a for a in mdl[target_chain_id].get_atoms()
               if a.name in (_DONORS | _ACCEPTORS)]

    hbond_count = 0
    for b_atom in b_polar:
        for t_atom in t_polar:
            d = np.linalg.norm(b_atom.coord - t_atom.coord)
            if d >= _HBOND_CUTOFF:
                continue
            # binder → target direction
            if b_atom.name in _DONORS and t_atom.name in _ACCEPTORS:
                hbond_count += 1
            # target → binder direction (counted once, not double-counted)
            elif b_atom.name in _ACCEPTORS and t_atom.name in _DONORS:
                hbond_count += 1

    return {
        "buried_surface_area_A2":        buried_surface_area,
        "contact_molecular_surface_A2":  contact_molecular_surface,
        "interface_contact_count":       interface_contacts,
        "ddG_estimated_kcal_mol":        ddg,
        "sap_score":                     sap_score,
        "hbond_count":                   hbond_count,
    }
