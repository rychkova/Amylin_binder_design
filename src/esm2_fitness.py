import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import numpy as np
import pandas as pd
from transformers import EsmTokenizer, EsmForMaskedLM
from tqdm import tqdm

def compute_pseudo_perplexity(sequence: str, model, tokenizer, device="cpu") -> float:
    """
    Computes the exact Pseudo-Perplexity (PPL) of a protein sequence using ESM-2
    by masking each amino acid position one-by-one.
    """
    model.eval()
    tokenize_results = tokenizer(sequence, return_tensors="pt")
    input_ids_original = tokenize_results["input_ids"].to(device) # Shape: [1, L + 2] (includes <cls> and <eos>)
    
    # Strip out special token padding for positioning loops
    actual_tokens = input_ids_original[0, 1:-1]
    seq_len = len(actual_tokens)
    
    total_nll = 0.0
    
    # Loop through each amino acid position to mask and score it
    with torch.no_grad():
        for i in range(1, seq_len + 1): # Shift by 1 to skip leading <cls> token
            # Create a clean copy of original tokens to apply a single mask
            masked_input_ids = input_ids_original.clone()
            true_token_id = masked_input_ids[0, i].item()
            
            # Inject mask token
            masked_input_ids[0, i] = tokenizer.mask_token_id
            
            # Forward pass through ESM-2
            outputs = model(masked_input_ids)
            logits = outputs.logits # Shape: [1, L+2, Vocab_Size]
            
            # Convert logits to log probabilities using log_softmax
            log_probs = torch.log_softmax(logits[0, i], dim=-1)
            
            # Extract log probability of the correct, original amino acid
            true_token_log_prob = log_probs[true_token_id].item()
            
            # Negative Log Likelihood
            total_nll += -true_token_log_prob
            
    # Calculate Mean NLL and exponentiate to get Pseudo-Perplexity
    mean_nll = total_nll / seq_len
    pseudo_perplexity = np.exp(mean_nll)
    
    return float(pseudo_perplexity)

def run_fitness_screening(csv_input_path: str, csv_output_path: str, binder_length_cutoff: int):
    """
    Loads your top 7 filtered candidates, isolates their binder sequences,
    scores their evolutionary fitness, and ranks them.
    """
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🧬 Initializing ESM-2 Fitness Scanner on device: {device.upper()}")
    
    # Load the 650M parameter ESM-2 model from Hugging Face
    model_name = "facebook/esm2_t33_650M_UR50D"
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name).to(device)
    
    # Load your top 7 candidate dataframe
    df = pd.read_csv(csv_input_path)
    
    ppl_scores = []
    
    print(f"📊 Processing {len(df)} structural leads...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        binder_seq = row["binder_seq"]
        
        if pd.isna(binder_seq) or str(binder_seq).strip() == "":
            print(f"⚠️  Skipping {row['variant_id']} — empty binder_seq")
            ppl_scores.append(None)
            continue
        
        # Optionally trim to a fixed length (set binder_length_cutoff=None to use full sequence)
        binder_sequence = str(binder_seq)[:binder_length_cutoff] if binder_length_cutoff else str(binder_seq)
        
        try:
            ppl = compute_pseudo_perplexity(binder_sequence, model, tokenizer, device)
            ppl_scores.append(ppl)
        except Exception as e:
            print(f"❌ Error scoring variant {row['variant_id']}: {e}")
            ppl_scores.append(None)
            
    # Append scores to your candidate matrix
    df["esm2_pseudo_perplexity"] = ppl_scores
    
    # CRITICAL: Lower perplexity means a more "natural", high-fitness sequence!
    df_ranked = df.sort_values(by="esm2_pseudo_perplexity", ascending=True)
    
    df_ranked.to_csv(csv_output_path, index=False)
    print(f"🎉 Fitness screening complete. Ranked ledger saved to: {csv_output_path}")
    
    # Display top performing sequences
    print("\n👑 Top 3 Recommended Candidates for Gene Synthesis:")
    print(df_ranked[["variant_id", "esm2_pseudo_perplexity", "interface_pae", "buried_surface_area_A2"]].head(3).to_string(index=False))

if __name__ == "__main__":
    # Example execution paths
    run_fitness_screening(
        csv_input_path="./data/AF2_initial_guess_results/tier3_candidates.csv",
        csv_output_path="./data/ESM2_results/final_ranked_wetlab_leads.csv",
        binder_length_cutoff=None  # binder_seq is already isolated; set an int to trim
    )
