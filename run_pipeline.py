import os
import re
import sys
import gc
import glob
import time
import csv
from datetime import datetime
import numpy as np
import pandas as pd
import jax
from Bio import SeqIO


class _Tee:
    """Write to both the original stream and a log file simultaneously."""
    def __init__(self, stream, log_path: str):
        self._stream = stream
        self._log    = open(log_path, "a", buffering=1)  # line-buffered

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def close(self):
        self._log.close()

from src.af2_initial_guess import (
    build_model_runner,
    extract_chain_sequence,
    get_atom_positions_and_masks,
    run_af2,
    calculate_interface_pae,
)

from src.openmm_relax import openmm_relax_pdb
from src.biopython_interface_analyzer import calculate_open_metrics

# =====================================================================
# DIRECTORY SETTINGS
# =====================================================================
DATA_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PDB_DIR    = os.path.join(DATA_DIR, "RFdiffusion_pdbs")
FASTA_DIR  = os.path.join(DATA_DIR, "ProteinMPNN_fasta")

# Set to a previous run directory to skip AF2 and reuse its PDB outputs
# (useful for debugging downstream steps only).
REUSE_RUN_DIR = None

# Set to an existing run ID to resume a crashed run from where it left off.
# The existing CSV is read to build the skip-list; new rows are appended.
# Set to None to start a fresh run.
RESUME_RUN_ID = None

RUN_ID      = RESUME_RUN_ID if RESUME_RUN_ID else datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR  = os.path.join(DATA_DIR, "AF2_initial_guess_results", RUN_ID)
PDB_OUT_DIR = os.path.join(OUTPUT_DIR, "PDB")

os.makedirs(PDB_OUT_DIR, exist_ok=True)  # also creates OUTPUT_DIR

TARGET_LEN = 37   # human amylin (chain A)


def ts() -> str:
    """Return a compact timestamp string for log lines."""
    return datetime.now().strftime("%H:%M:%S")


def select_top_sequences(fasta_path: str, top_n: int = 100) -> list:
    """
    Parse a ProteinMPNN FASTA and return the top_n sequences ranked by
    per-residue score (lower NLL = better sequence-structure fit).

    Skips the first entry (the all-G RFdiffusion backbone reference).

    Returns a list of dicts with keys:
        variant_id, binder_seq, mpnn_score, global_score, seq_recovery
    """
    candidates = []
    for idx, record in enumerate(SeqIO.parse(fasta_path, "fasta")):
        if idx == 0:
            continue  # skip all-G reference

        desc = record.description
        score_m        = re.search(r'score=([\d.]+)',        desc)
        global_score_m = re.search(r'global_score=([\d.]+)', desc)
        seq_rec_m      = re.search(r'seq_recovery=([\d.]+)', desc)
        sample_m       = re.search(r'sample=(\d+)',          desc)

        candidates.append({
            "variant_id":    f"sample={sample_m.group(1)}" if sample_m else record.id,
            "binder_seq":    str(record.seq),
            "mpnn_score":    float(score_m.group(1))        if score_m        else float("inf"),
            "global_score":  float(global_score_m.group(1)) if global_score_m else float("inf"),
            "seq_recovery":  float(seq_rec_m.group(1))      if seq_rec_m      else float("nan"),
        })

    # Rank by mpnn_score ascending (lower = better)
    candidates.sort(key=lambda x: x["mpnn_score"])
    selected = candidates[:top_n]

    print(f"  Selected top {len(selected)} / {len(candidates)} sequences "
          f"(score range: {selected[0]['mpnn_score']:.4f} – {selected[-1]['mpnn_score']:.4f})")
    return selected

# =====================================================================
# BATCH EXECUTION
# =====================================================================
def main():
    log_path = os.path.join(OUTPUT_DIR, "log.out")
    tee = _Tee(sys.stdout, log_path)
    sys.stdout = tee

    pipeline_start = time.time()
    print(f"[{ts()}] Log file: {log_path}")

    if REUSE_RUN_DIR:
        reuse_pdb_dir = os.path.join(
            DATA_DIR, "AF2_initial_guess_results", REUSE_RUN_DIR, "PDB"
        )
        print(f"[{ts()}] REUSE_RUN_DIR={REUSE_RUN_DIR} — skipping AF2, "
              f"loading PDBs from {reuse_pdb_dir}")
        model_runner = None
    else:
        print(f"[{ts()}] Initializing AF2 model runner…")
        model_runner = build_model_runner()
        print(f"[{ts()}] Model runner ready. ({time.time() - pipeline_start:.1f}s)\n")

    pdb_files = sorted(glob.glob(os.path.join(PDB_DIR, "*.pdb"))) # remove [:1] for full run
    if not pdb_files:
        raise FileNotFoundError(f"No PDB files found in {PDB_DIR}")

    # CSV written incrementally so progress survives a crash
    raw_csv = os.path.join(OUTPUT_DIR, "af2_initial_guess_raw_matrix.csv")
    _CSV_FIELDS = [
        "base_template", "variant_id", "binder_seq",
        "mpnn_score", "global_score", "seq_recovery",
        "mean_plddt", "plddt_binder", "plddt_target",
        "pae_binder", "pae_target", "interface_pae",
        "potential_energy_kj_mol",
        "buried_surface_area_A2", "contact_molecular_surface_A2",
        "interface_contact_count", "ddG_estimated_kcal_mol",
        "sap_score", "hbond_count",
    ]
    # Load already-completed rows when resuming a crashed run
    done_keys: set = set()
    csv_exists = os.path.exists(raw_csv)
    if csv_exists:
        existing = pd.read_csv(raw_csv)
        for _, r in existing.iterrows():
            done_keys.add((r["base_template"], r["variant_id"]))
        print(f"[{ts()}] Resuming — {len(done_keys)} sequences already done, skipping them.")

    csv_fh     = open(raw_csv, "a", newline="", buffering=1)
    csv_writer = csv.DictWriter(csv_fh, fieldnames=_CSV_FIELDS)
    if not csv_exists:
        csv_writer.writeheader()  # only write header for a brand-new file

    records_log = []

    for pdb_path in pdb_files:
        pdb_basename = os.path.basename(pdb_path)
        design_id    = os.path.splitext(pdb_basename)[0]
        pdb_start    = time.time()

        print(f"[{ts()}] --- Processing: {design_id} ---")

        # ── load initial-guess coordinates and atom masks ──────────────
        try:
            all_atom_positions, all_atom_masks = get_atom_positions_and_masks(
                pdb_path, chain_order=["B", "A"]
            )
        except Exception as e:
            print(f"[{ts()}]   ❌ Failed to parse PDB {pdb_basename}: {e}")
            continue

        amylin_seq = extract_chain_sequence(pdb_path, chain_id="A")
        binder_len = all_atom_positions.shape[0] - len(amylin_seq)
        print(f"[{ts()}]   PDB parsed — binder {binder_len} aa, amylin {len(amylin_seq)} aa")

        # ── match ProteinMPNN FASTA ─────────────────────────────────────
        fasta_matches = (
            glob.glob(os.path.join(FASTA_DIR, f"*{design_id}*.fasta")) +
            glob.glob(os.path.join(FASTA_DIR, f"*{design_id}*.fa"))
        )
        if not fasta_matches:
            print(f"[{ts()}]   ⚠️  No FASTA found for {design_id}")
            continue

        fasta_path = fasta_matches[0]

        # ── select top sequences by ProteinMPNN score ──────────────────
        top_seqs = select_top_sequences(fasta_path, top_n=100) # remove [:1] for full run
        n_seqs   = len(top_seqs)

        variant_count = 0
        for seq_idx, entry in enumerate(top_seqs, start=1):
            variant_id = entry["variant_id"]
            binder_seq = entry["binder_seq"]
            seq_start  = time.time()

            if (design_id, variant_id) in done_keys:
                print(f"[{ts()}]   [{seq_idx}/{n_seqs}] {variant_id} already done, skipping")
                continue

            pdb_filename = f"{design_id}__{variant_id}.pdb"

            # 1. RUN AF2 INITIAL GUESS
            if REUSE_RUN_DIR:
                # ── reuse existing AF2 PDB, skip inference ──────────────
                pdb_out_path = os.path.join(reuse_pdb_dir, pdb_filename)
                if not os.path.exists(pdb_out_path):
                    print(f"[{ts()}]   ⚠️  PDB not found in reuse dir: {pdb_filename}, skipping")
                    continue
                scores = {"mean_plddt": float("nan"), "plddt_binder": float("nan"),
                          "plddt_target": float("nan"), "pae_binder": float("nan"),
                          "pae_target": float("nan"), "pae_interaction": float("nan")}
                print(f"[{ts()}]   [{seq_idx}/{n_seqs}] reusing {pdb_filename}")
            else:
                # ── run AF2 initial guess ───────────────────────────────
                print(f"[{ts()}]   [{seq_idx}/{n_seqs}] {variant_id}  "
                      f"mpnn_score={entry['mpnn_score']:.4f} — running AF2…")
                try:
                    scores = run_af2(
                        binder_seq         = binder_seq,
                        amylin_seq         = amylin_seq,
                        all_atom_positions = all_atom_positions,
                        all_atom_masks     = all_atom_masks,
                        model_runner       = model_runner,
                    )
                except Exception as e:
                    print(f"[{ts()}]   ❌ AF2 failed for {variant_id}: {e}")
                    continue

                elapsed_af2  = time.time() - seq_start
                pdb_out_path = os.path.join(PDB_OUT_DIR, pdb_filename)
                with open(pdb_out_path, "w") as fh:
                    fh.write(scores["pdb_string"])
                print(f"[{ts()}]   [{seq_idx}/{n_seqs}] AF2 done in {elapsed_af2:.1f}s — "
                      f"plddt_binder={scores['plddt_binder']:.1f}  "
                      f"interface_pae={scores['pae_interaction']:.2f}  "
                      f"→ {pdb_filename}")

            # 2. RUN OPENMM RELAXATION
            relaxed_pdb_path = os.path.join(
                PDB_OUT_DIR, f"{design_id}__{variant_id}_relaxed.pdb"
            )
            try:
                potential_energy = openmm_relax_pdb(
                    input_pdb  = pdb_out_path,
                    output_pdb = relaxed_pdb_path,
                )
                print(f"[{ts()}]   [{seq_idx}/{n_seqs}] relaxed → {os.path.basename(relaxed_pdb_path)}  "
                      f"E={potential_energy:.1f} kJ/mol")
            except Exception as e:
                print(f"[{ts()}]   ⚠️ OpenMM failed for {variant_id}: {e}")
                continue

            # 3. CALCULATE INTERFACE METRICS (run on the relaxed PDB)
            print(f"[{ts()}]   [{seq_idx}/{n_seqs}] calculating interface metrics…")
            try:
                bio_metrics = calculate_open_metrics(
                    pdb_path        = relaxed_pdb_path,
                    binder_chain_id = "B",
                    target_chain_id = "A",
                )
                print(f"[{ts()}]   [{seq_idx}/{n_seqs}] "
                      f"BSA={bio_metrics['buried_surface_area_A2']:.1f} Å²  "
                      f"CMS={bio_metrics['contact_molecular_surface_A2']:.1f} Å²  "
                      f"ddG≈{bio_metrics['ddG_estimated_kcal_mol']:.2f} kcal/mol  "
                      f"SAP={bio_metrics['sap_score']:.2f}  "
                      f"HB={bio_metrics['hbond_count']}  "
                      f"contacts={bio_metrics['interface_contact_count']}")
            except Exception as e:
                print(f"[{ts()}]   ⚠️ Biopython analysis failed for {variant_id}: {e}")
                continue

            # 4. LOG EVERYTHING — write to CSV immediately so no row is lost on crash
            row = {
                "base_template": design_id,
                "variant_id":    variant_id,
                "binder_seq":    binder_seq,
                "mpnn_score":    round(entry["mpnn_score"],       4),
                "global_score":  round(entry["global_score"],     4),
                "seq_recovery":  round(entry["seq_recovery"],     4),
                "mean_plddt":    round(scores["mean_plddt"],      3),
                "plddt_binder":  round(scores["plddt_binder"],    3),
                "plddt_target":  round(scores["plddt_target"],    3),
                "pae_binder":    round(scores["pae_binder"],      3),
                "pae_target":    round(scores["pae_target"],      3),
                "interface_pae": round(scores["pae_interaction"], 3),
                "potential_energy_kj_mol":       potential_energy,
                "buried_surface_area_A2":        bio_metrics["buried_surface_area_A2"],
                "contact_molecular_surface_A2":  bio_metrics["contact_molecular_surface_A2"],
                "interface_contact_count":       bio_metrics["interface_contact_count"],
                "ddG_estimated_kcal_mol":        bio_metrics["ddG_estimated_kcal_mol"],
                "sap_score":                     bio_metrics["sap_score"],
                "hbond_count":                   bio_metrics["hbond_count"],
            }
            records_log.append(row)
            csv_writer.writerow(row)
            done_keys.add((design_id, variant_id))
            variant_count += 1

        elapsed_pdb = time.time() - pdb_start
        print(f"[{ts()}]   ✅ {variant_count} sequences scored for {design_id} "
              f"({elapsed_pdb:.1f}s total, {elapsed_pdb/max(variant_count,1):.1f}s/seq)\n")

        # Release JAX compilation cache and Python objects accumulated over
        # the last 100 sequences to prevent memory exhaustion on long runs.
        jax.clear_caches()
        gc.collect()

    # =====================================================================
    # SAVE RESULTS
    # =====================================================================
    csv_fh.close()
    df_results = pd.DataFrame(records_log)
    print(f"[{ts()}] 💾 Full results saved to: {raw_csv}")

    if df_results.empty:
        print(f"[{ts()}] ⚠️  No variants scored. Exiting.")
        return

    total_elapsed = time.time() - pipeline_start
    print(f"[{ts()}] Pipeline finished in {total_elapsed:.1f}s "
          f"({total_elapsed/60:.1f} min)")

    sys.stdout = tee._stream  # restore original stdout
    tee.close()


if __name__ == "__main__":
    main()
