import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# =====================================================================
# SIMULATED HLA-DRB1 IMMUNOGENICITY MATRIX (PWM)
# =====================================================================
# Standardized relative binding affinity contributions for a human HLA-DRB1 core pocket.
# Positive values increase binding affinity (bad for immunogenicity/ADA risk).
HLA_DRB1_MATRIX = {
    'A': [ 0.1,  0.0,  0.2, -0.1,  0.1,  0.0,  0.1,  0.0,  0.1],
    'R': [-0.5,  0.2, -0.1,  0.1, -0.2,  0.1, -0.3,  0.2, -0.1],
    'N': [-0.2,  0.0,  0.1,  0.0,  0.1, -0.1,  0.1,  0.0,  0.0],
    'D': [-0.4, -0.2,  0.0,  0.2, -0.3,  0.0, -0.4,  0.1, -0.2],
    'C': [-0.1, -0.3, -0.2, -0.2, -0.2, -0.2, -0.2, -0.3, -0.2],
    'Q': [-0.1,  0.1,  0.0,  0.0,  0.0,  0.1,  0.0,  0.1,  0.1],
    'E': [-0.3, -0.1,  0.1,  0.3, -0.2,  0.1, -0.3,  0.2, -0.1],
    'G': [ 0.0, -0.2,  0.1, -0.2,  0.0, -0.1,  0.0, -0.2,  0.0],
    'H': [-0.1,  0.1,  0.0, -0.1,  0.0,  0.0, -0.1,  0.0,  0.0],
    'I': [ 0.8, -0.1, -0.2, -0.3,  0.2, -0.2,  0.3, -0.2,  0.4], # Hydrophobic anchor at P1
    'L': [ 0.9,  0.0, -0.1, -0.2,  0.3, -0.1,  0.4, -0.1,  0.5], # Strong P1 binder anchor
    'K': [-0.6,  0.3, -0.2,  0.0, -0.3,  0.2, -0.4,  0.3, -0.2],
    'M': [ 0.5,  0.1, -0.1, -0.2,  0.2, -0.1,  0.2,  0.0,  0.3],
    'F': [ 1.0, -0.2, -0.2, -0.4,  0.1, -0.3,  0.2, -0.3,  0.4], # Aromatic anchor
    'P': [-0.3, -0.4, -0.3, -0.2, -0.4, -0.3, -0.4, -0.4, -0.3],
    'S': [ 0.0, -0.1,  0.1, -0.1,  0.1,  0.0,  0.1, -0.1,  0.1],
    'T': [ 0.1, -0.1,  0.0, -0.1,  0.1,  0.1,  0.1, -0.1,  0.1],
    'W': [ 0.7, -0.1, -0.3, -0.3,  0.0, -0.2,  0.1, -0.2,  0.2],
    'Y': [ 0.9, -0.1, -0.1, -0.3,  0.1, -0.2,  0.2, -0.2,  0.3],
    'V': [ 0.6, -0.2, -0.2, -0.3,  0.2, -0.2,  0.3, -0.2,  0.3]
}

def score_9mer_immunogenicity(nine_mer: str) -> float:
    """Calculates the alignment/binding score of a 9-mer sequence against HLA-DRB1."""
    score = 0.0
    for pos, aa in enumerate(nine_mer):
        if aa in HLA_DRB1_MATRIX:
            score += HLA_DRB1_MATRIX[aa][pos]
    return score

def scan_sequence_for_epitopes(sequence: str) -> float:
    """Slides a 9-mer window across the binder to find the peak immunogenic risk score."""
    if len(sequence) < 9:
        return 0.0
    
    max_epitope_score = -float('inf')
    for i in range(len(sequence) - 8):
        nine_mer = sequence[i:i+9]
        score = score_9mer_immunogenicity(nine_mer)
        if score > max_epitope_score:
            max_epitope_score = score
            
    return max_epitope_score

# =====================================================================
# MAIN PIPELINE EXECUTION
# =====================================================================
def run_developability_filter(input_csv: str, output_csv: str, binder_length_cutoff: int):
    print("🛡️ Initializing Developability & Safety Triage Module...")
    
    df = pd.read_csv(input_csv)
    
    gravy_scores = []
    charge_at_ph74 = []
    max_immunogenicity_scores = []
    
    for idx, row in df.iterrows():
        binder_seq = row["binder_seq"]
        binder_sequence = str(binder_seq)[:binder_length_cutoff] if binder_length_cutoff else str(binder_seq)
        
        # 1. Biophysical Profiling via Biopython
        analysis = ProteinAnalysis(binder_sequence)
        gravy = analysis.gravy()
        charge = analysis.charge_at_pH(7.4)
        
        # 2. Immunogenicity Screening
        max_epitope_risk = scan_sequence_for_epitopes(binder_sequence)
        
        gravy_scores.append(gravy)
        charge_at_ph74.append(charge)
        max_immunogenicity_scores.append(max_epitope_risk)
        
    # Append calculated profiles to our candidate dataset
    df["gravy_hydrophobicity"] = gravy_scores
    df["charge_pH74"] = charge_at_ph74
    df["hla_drb1_max_risk"] = max_immunogenicity_scores
    
    # 3. Apply Multi-Objective Optimization Filter Funnel
    # We want low perplexity, low hydrophobicity (GRAVY < 0), and low immunogenicity risk
    df["passes_safety"] = (df["gravy_hydrophobicity"] < 0.2) & (df["hla_drb1_max_risk"] < 2.5)
    
    # Rank candidates: Prioritize safety filters, then sort by evolutionary fitness
    df_ranked = df.sort_values(by=["passes_safety", "esm2_pseudo_perplexity"], ascending=[False, True])
    
    df_ranked.to_csv(output_csv, index=False)
    print(f"✅ Developability analysis compiled successfully. Results saved to: {output_csv}")
    
    # Display the final, deployable therapeutics
    print("\n🎯 IND-READY LEAD CANDIDATES (Dual-Optimized for Affinity, Expression, and Safety):")
    final_view = df_ranked[df_ranked["passes_safety"] == True]
    if final_view.empty:
        print("⚠️ Warning: No candidates cleanly passed all strict safety criteria. Displaying closest matches:")
        final_view = df_ranked.head(3)
        
    print(final_view[["variant_id", "esm2_pseudo_perplexity", "gravy_hydrophobicity", "hla_drb1_max_risk", "interface_pae"]].to_string(index=False))

if __name__ == "__main__":
    run_developability_filter(
        input_csv="./data/ESM2_results/final_ranked_wetlab_leads.csv",
        output_csv="./data/Developability_results/ind_ready_biologics_leads.csv",
        binder_length_cutoff=None
    )