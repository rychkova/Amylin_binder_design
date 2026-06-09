"""
AlphaFold2 initial-guess helpers for amylin binder design.

Mirrors the featurization logic of dl_binder_design/af2_initial_guess/predict.py
without requiring PyRosetta.
"""

import os
import sys
from typing import List, Tuple

import numpy as np
import jax
import jax.numpy as jnp

from alphafold.common import protein, residue_constants, confidence
from alphafold.model import data, config, model
from alphafold.data import pipeline

# ---------------------------------------------------------------------------
# Amino acid helpers
# ---------------------------------------------------------------------------

_AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def extract_chain_sequence(pdb_path: str, chain_id: str) -> str:
    """Return the one-letter amino acid sequence for *chain_id* in the PDB."""
    seen = {}
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            if line[21] != chain_id:
                continue
            key = (line[22:26].strip(), line[26].strip())  # (resSeq, iCode)
            if key not in seen:
                seen[key] = _AA3TO1.get(line[17:20].strip(), "X")
    return "".join(seen.values())


# ---------------------------------------------------------------------------
# PDB coordinate / mask parsing  (no PyRosetta)
# ---------------------------------------------------------------------------

def _parse_chain(lines: List[str], chain_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (positions [L,37,3], masks [L,37]) for a single chain."""
    residues: dict = {}
    res_order: list = []

    for line in lines:
        if not line.startswith("ATOM"):
            continue
        if line[21] != chain_id:
            continue
        atom_name = line[12:16].strip()
        key = (line[22:26].strip(), line[26].strip())
        if key not in residues:
            residues[key] = {}
            res_order.append(key)
        residues[key][atom_name] = [
            float(line[30:38]), float(line[38:46]), float(line[46:54])
        ]

    n = len(res_order)
    pos  = np.zeros([n, residue_constants.atom_type_num, 3], dtype=np.float32)
    mask = np.zeros([n, residue_constants.atom_type_num],    dtype=np.float32)

    for i, key in enumerate(res_order):
        for atom_name, xyz in residues[key].items():
            if atom_name in residue_constants.atom_order:
                idx = residue_constants.atom_order[atom_name]
                pos[i, idx]  = xyz
                mask[i, idx] = 1.0

    return pos, mask


def get_atom_positions_and_masks(
    pdb_path: str, chain_order: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse all-atom positions and masks for the listed chains, concatenated
    along the residue axis in *chain_order* order.

    Returns
    -------
    positions : np.ndarray  [num_res, 37, 3]
    masks     : np.ndarray  [num_res, 37]
    """
    with open(pdb_path) as fh:
        lines = fh.readlines()

    pos_parts, mask_parts = [], []
    for ch in chain_order:
        p, m = _parse_chain(lines, ch)
        pos_parts.append(p)
        mask_parts.append(m)

    return np.concatenate(pos_parts, axis=0), np.concatenate(mask_parts, axis=0)


def load_pdb_as_initial_guess(binder_target_pdb_path: str) -> np.ndarray:
    """
    Parses the RFdiffusion output PDB (chains A + B) and returns atom positions
    [num_residues, 37, 3] ordered binder-first (B then A) to match the combined
    sequence used downstream: binder_seq + amylin_seq.
    """
    with open(binder_target_pdb_path) as fh:
        pdb_string = fh.read()

    chains_in_file: List[str] = []
    for line in pdb_string.splitlines():
        if line.startswith("ATOM"):
            ch = line[21]
            if ch not in chains_in_file:
                chains_in_file.append(ch)

    if len(chains_in_file) == 1:
        return protein.from_pdb_string(pdb_string).atom_positions

    # Binder (B) first, then target (A) — must match sequence order in run_pipeline
    chain_order = [c for c in ["B", "A"] if c in chains_in_file]
    for c in chains_in_file:
        if c not in chain_order:
            chain_order.append(c)

    positions, _ = get_atom_positions_and_masks(binder_target_pdb_path, chain_order)
    return positions


# ---------------------------------------------------------------------------
# Featurization helpers  (ported from af2_util.py, no PyRosetta)
# ---------------------------------------------------------------------------

def _generate_template_features(
    seq: str,
    all_atom_positions: np.ndarray,
    all_atom_masks: np.ndarray,
    residue_mask: List[bool],
) -> dict:
    """
    Build AF2 template features.
    residue_mask[i] = True  → supply template coords for residue i (target)
    residue_mask[i] = False → zero-out coords (binder — let AF2 predict)
    """
    pos_split  = np.split(all_atom_positions, all_atom_positions.shape[0])
    mask_split = np.split(all_atom_masks,     all_atom_masks.shape[0])

    out_pos, out_mask, out_seq, out_conf = [], [], [], []

    for idx, aa in enumerate(seq):
        if residue_mask[idx]:
            out_pos.append(pos_split[idx][0])
            out_mask.append(mask_split[idx][0])
            out_seq.append(aa)
            out_conf.append(9)
        else:
            out_pos.append(np.zeros((residue_constants.atom_type_num, 3)))
            out_mask.append(np.zeros(residue_constants.atom_type_num))
            out_seq.append("-")
            out_conf.append(-1)

    out_seq_str = "".join(out_seq)
    templates_aatype = residue_constants.sequence_to_onehot(
        out_seq_str, residue_constants.HHBLITS_AA_TO_ID
    )

    return {
        "template_all_atom_positions": np.array(out_pos)[None],
        "template_all_atom_masks":      np.array(out_mask)[None],
        "template_sequence":            [out_seq_str.encode()],
        "template_aatype":              np.array(templates_aatype)[None],
        "template_confidence_scores":   np.array(out_conf)[None],
        "template_domain_names":        [b"none"],
        "template_release_date":        [b"none"],
    }


def _parse_initial_guess(all_atom_positions: np.ndarray) -> jnp.ndarray:
    """Convert numpy atom positions to the JAX initial-guess tensor."""
    parts = np.split(all_atom_positions, all_atom_positions.shape[0])
    return jnp.array([p[0] for p in parts])


def _check_residue_distances(
    all_positions: np.ndarray,
    all_positions_mask: np.ndarray,
    max_amide_distance: float = 3.0,
) -> List[int]:
    """Return zero-indexed positions where a chain break should be inserted."""
    breaks: List[int] = []
    c_pos = residue_constants.atom_order["C"]
    n_pos = residue_constants.atom_order["N"]
    prev_unmasked = False
    prev_c = None
    for i, (coords, mask) in enumerate(zip(all_positions, all_positions_mask)):
        this_unmasked = bool(mask[c_pos]) and bool(mask[n_pos])
        if this_unmasked:
            if prev_unmasked:
                dist = np.linalg.norm(coords[n_pos] - prev_c)
                if dist > max_amide_distance:
                    breaks.append(i)
            prev_c = coords[c_pos]
        prev_unmasked = this_unmasked
    return breaks


def _insert_truncations(residue_index: np.ndarray, breaks: List[int]) -> np.ndarray:
    for break_i in breaks:
        residue_index[break_i:] += 200
    return residue_index


# ---------------------------------------------------------------------------
# Model initialisation
# ---------------------------------------------------------------------------

# Default: look for weights next to predict.py (dl_binder_design convention)
_DEFAULT_PARAMS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "dl_binder_design", "af2_initial_guess", "model_weights",
)


def build_model_runner(
    params_dir: str = _DEFAULT_PARAMS_DIR,
    model_name: str = "model_1_ptm",
    n_recycles: int = 3,
):
    """
    Initialise and return the AF2 RunModel object.

    Parameters
    ----------
    params_dir : str
        Directory containing ``params_model_1_ptm.npz`` (or equivalent).
        Defaults to dl_binder_design/af2_initial_guess/model_weights/.
        Override via the AF2_PARAMS_DIR environment variable.
    """
    params_dir = os.environ.get("AF2_PARAMS_DIR", params_dir)

    model_config = config.model_config(model_name)
    model_config.data.eval.num_ensemble = 1
    model_config.data.common.num_recycle = n_recycles
    model_config.model.num_recycle = n_recycles
    model_config.model.embeddings_and_evoformer.initial_guess = True
    model_config.data.common.max_extra_msa = 5
    model_config.data.eval.max_msa_clusters = 5

    model_params = data.get_model_haiku_params(
        model_name=model_name, data_dir=params_dir
    )
    return model.RunModel(model_config, model_params)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Chain-relabelling helper
# ---------------------------------------------------------------------------

def _relabel_chains(pdb_string: str, binder_len: int) -> str:
    """Re-assign chain IDs in an AF2 single-chain PDB output.

    AF2's protein.to_pdb() writes everything as chain A.  This function
    assigns chain B to the first *binder_len* residues (the designed binder)
    and keeps chain A for the remaining residues (the target), inserting a
    TER record at the chain boundary.
    """
    out_lines: List[str] = []
    seen_residues: List[int] = []   # ordered unique residue indices
    ter_written = False

    for line in pdb_string.splitlines():
        if not line.startswith("ATOM"):
            out_lines.append(line)
            continue

        # Residue sequence number is at columns 23-26 (0-indexed 22-25)
        res_idx = int(line[22:26])
        if res_idx not in seen_residues:
            seen_residues.append(res_idx)

        residue_number = len(seen_residues)

        if residue_number <= binder_len:
            chain = "B"
        else:
            # Insert TER between the two chains
            if not ter_written:
                prev = out_lines[-1]
                ter = (f"TER   {int(prev[6:11])+1:>5}      "
                       f"{prev[17:20]:>3} B{int(prev[22:26]):>4}")
                out_lines.append(ter)
                ter_written = True
            chain = "A"

        out_lines.append(line[:21] + chain + line[22:])

    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# Main inference entry point
# ---------------------------------------------------------------------------

def run_af2(
    binder_seq: str,
    amylin_seq: str,
    all_atom_positions: np.ndarray,
    all_atom_masks: np.ndarray,
    model_runner,
    max_amide_dist: float = 3.0,
) -> dict:
    """
    Run AF2 initial-guess prediction for one binder sequence against amylin.

    Parameters
    ----------
    binder_seq        : Binder amino acid sequence (ProteinMPNN output, chain B).
    amylin_seq        : Amylin target sequence (chain A from PDB).
    all_atom_positions: [num_res, 37, 3] — binder residues first, then amylin.
    all_atom_masks    : [num_res, 37]   — corresponding atom existence mask.
    model_runner      : AF2 RunModel from build_model_runner().

    Returns
    -------
    dict with keys: plddt, pae, mean_plddt, plddt_binder, plddt_target,
                    pae_binder, pae_target, pae_interaction
    """
    full_seq   = binder_seq + amylin_seq
    binder_len = len(binder_seq)
    target_len = len(amylin_seq)

    # Template: fix target residues (True), let binder be predicted (False)
    residue_mask = [False] * binder_len + [True] * target_len

    template_dict = _generate_template_features(
        full_seq, all_atom_positions, all_atom_masks, residue_mask
    )

    feature_dict = {
        **pipeline.make_sequence_features(
            sequence=full_seq, description="binder_target", num_res=len(full_seq)
        ),
        **pipeline.make_msa_features(
            msas=[[full_seq]],
            deletion_matrices=[[[0] * len(full_seq)]],
        ),
        **template_dict,
    }

    # Insert chain break between binder and target in residue_index
    breaks = _check_residue_distances(all_atom_positions, all_atom_masks, max_amide_dist)
    feature_dict["residue_index"] = _insert_truncations(
        feature_dict["residue_index"], breaks
    )

    feature_dict = model_runner.process_features(feature_dict, random_seed=0)

    initial_guess = _parse_initial_guess(all_atom_positions)

    # dl_binder_design-modified AF2 accepts initial_guess as 4th positional arg
    prediction_result = model_runner.apply(
        model_runner.params,
        jax.random.PRNGKey(0),
        feature_dict,
        initial_guess,
    )

    plddt = confidence.compute_plddt(
        prediction_result["predicted_lddt"]["logits"][...]
    )
    conf = confidence.compute_predicted_aligned_error(
        prediction_result["predicted_aligned_error"]["logits"][...],
        prediction_result["predicted_aligned_error"]["breaks"][...],
    )
    pae = conf["predicted_aligned_error"]

    # Build PDB string with pLDDT stored in b-factors
    structure_module = prediction_result["structure_module"]
    pred_protein = protein.Protein(
        aatype          = feature_dict["aatype"][0],
        atom_positions  = structure_module["final_atom_positions"][...],
        atom_mask       = structure_module["final_atom_mask"][...],
        residue_index   = feature_dict["residue_index"][0] + 1,
        b_factors       = np.tile(plddt[:, None], (1, 37)),
    )
    pdb_string = _relabel_chains(protein.to_pdb(pred_protein), binder_len)

    return {
        "plddt":           plddt,
        "pae":             pae,
        "pdb_string":      pdb_string,
        "mean_plddt":      float(np.mean(plddt)),
        "plddt_binder":    float(np.mean(plddt[:binder_len])),
        "plddt_target":    float(np.mean(plddt[binder_len:])),
        "pae_binder":      float(np.mean(pae[:binder_len, :binder_len])),
        "pae_target":      float(np.mean(pae[binder_len:, binder_len:])),
        "pae_interaction": float(calculate_interface_pae(pae, binder_len, target_len)),
    }


# ---------------------------------------------------------------------------
# Legacy helpers (kept for backward compatibility)
# ---------------------------------------------------------------------------

def run_with_initial_guess(sequence: str, initial_coords: np.ndarray, af2_runner):
    """Legacy wrapper used by earlier pipeline versions."""
    feature_dict = af2_runner.process_sequence(sequence)
    feature_dict["prev_pos"] = initial_coords
    prediction_result = af2_runner.predict(feature_dict)
    plddt = prediction_result["plddt"]
    pae   = prediction_result["predicted_aligned_error"]
    return prediction_result, plddt, pae


def calculate_interface_pae(
    pae_matrix: np.ndarray, binder_len: int, target_len: int
) -> float:
    """Mean PAE across the binder→target interface block."""
    block = pae_matrix[0:binder_len, binder_len : binder_len + target_len]
    return float(np.mean(block))
