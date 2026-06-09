# Amylin Binder Design

Computational pipeline for designing and triaging de novo protein binders against human amylin (IAPP). Starting from RFdiffusion backbone scaffolds and ProteinMPNN sequences, the pipeline runs AlphaFold2 initial-guess scoring, OpenMM relaxation, interface analysis, ESM-2 fitness screening, and a biophysical developability filter to produce a ranked shortlist of wet-lab leads.

---

## Background

This pipeline extends the amylin binder design workflow described in [Liu et al., *Nature*, 2025](https://doi.org/10.1038/s41586-025-09248-9) with three key contributions:

- **PyRosetta-free implementation.** The original AF2 initial-guess pipeline ([dl_binder_design](https://github.com/nrbennet/dl_binder_design)) depends on PyRosetta, which is free only for academic use. This pipeline replaces PyRosetta entirely with open-source alternatives — OpenMM for structure relaxation and Biopython for interface metrics — removing the license restriction.

- **ESM-2 evolutionary fitness ranking.** Candidates passing the structural tier filters are scored by ESM-2 650M pseudo-perplexity, a zero-shot measure of how natural a sequence looks to the language model. Lower pseudo-perplexity correlates with higher expression yield and in-solution stability, so ranking by this metric prioritises leads most likely to survive gene synthesis and in vitro characterisation.

- **Developability filter.** A biophysical and immunogenicity screen flags candidates that would fail manufacturing or clinical development. GRAVY hydrophobicity and net charge at pH 7.4 identify sequences prone to aggregation or precipitation under formulation conditions. An HLA-DRB1 PWM score eliminates sequences predicted to contain strong MHC-II epitopes, reducing the risk of anti-drug antibody (ADA) responses in patients.

---

## Pipeline overview

```
RFdiffusion backbones (PDB)
        │
        ▼
ProteinMPNN sequences (FASTA)  →  top 100 per design by MPNN score
        │
        ▼
AF2 initial guess  (run_pipeline.py)
  ├─ AlphaFold2 structure prediction (binder templated on RFdiffusion backbone)
  ├─ OpenMM AMBER14 / OBC2 energy minimisation
  └─ Biopython interface metrics (BSA, CMS, ddG, SAP, H-bonds, contacts)
        │
        ▼
Tier filter  (tier_filtering.ipynb)
  Tier 1: plddt_binder ≥ 80, interface_pae ≤ 10
  Tier 2: BSA ≥ 1000 Å², H-bonds ≥ 3, contacts ≥ 30
  Tier 3: SAP score ≤ 20  →  tier3_candidates.csv
        │
        ▼
ESM-2 fitness  (src/esm2_fitness.py)
  Pseudo-perplexity via ESM-2 650M masked-LM  →  lower = more natural sequence
        │
        ▼
Developability filter  (src/developability.py)
  GRAVY hydrophobicity, charge at pH 7.4, HLA-DRB1 immunogenicity PWM
        │
        ▼
ind_ready_biologics_leads.csv  (ranked wet-lab shortlist)
```

**Chain convention throughout:** binder = chain B, amylin target = chain A.

---

## Repository structure

```
Amylin_binder_design/
├── run_pipeline.py              # Main AF2 → OpenMM → metrics pipeline
├── tier_filtering.ipynb         # Tier filtering and exploratory analysis
├── envs/
│   ├── med_chem.yml             # Conda environment spec
│   └── setup_med_chem.sh        # Post-install path wiring
├── src/
│   ├── af2_initial_guess.py     # AF2 featurisation and inference helpers
│   ├── openmm_relax.py          # AMBER14 energy minimisation
│   ├── biopython_interface_analyzer.py  # BSA, CMS, ddG, SAP, H-bond metrics
│   ├── esm2_fitness.py          # ESM-2 pseudo-perplexity scoring
│   └── developability.py        # Biophysical + immunogenicity filter
└── data/
    ├── RFdiffusion_pdbs/        # Input: 10 RFdiffusion backbone PDBs
    ├── ProteinMPNN_fasta/       # Input: 10 ProteinMPNN FASTA files
    ├── AF2_initial_guess_results/
    │   ├── af2_initial_guess_raw_matrix.csv  # All 1000 variants scored
    │   └── tier3_candidates.csv              # Candidates passing all 3 tiers
    ├── ESM2_results/
    │   └── final_ranked_wetlab_leads.csv
    └── Developability_results/
        ├── ind_ready_biologics_leads.csv
        └── PDB/                 # Relaxed PDBs for the final wet-lab leads
```

> **Note:** `run_pipeline.py` writes per-run outputs to `data/AF2_initial_guess_results/<RUN_ID>/` (timestamped, excluded from git). The consolidated CSVs above represent the completed run.

---

## Requirements

- macOS arm64 (Apple Silicon) — the environment is configured for this platform
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Mambaforge
- The [dl_binder_design](https://github.com/nrbennet/dl_binder_design) repository cloned as a sibling directory — provides a modified AlphaFold2 with templating and initial-guess inference ([Bennett et al., Nature Communications, 2023](https://doi.org/10.1038/s41467-023-38328-5)):
  ```bash
  git clone https://github.com/nrbennet/dl_binder_design.git
  ```
  Expected layout:
  ```
  your_projects_dir/
  ├── Amylin_binder_design/   ← this repo
  └── dl_binder_design/       ← AF2 fork (must be at this relative path)
  ```
- AF2 model weights placed in `dl_binder_design/af2_initial_guess/model_weights/`:
  ```bash
  cd dl_binder_design/af2_initial_guess
  mkdir -p model_weights/params && cd model_weights/params
  wget https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
  tar --extract --verbose --file=alphafold_params_2022-12-06.tar
  ```

---

## Setup

**1. Create the conda environment**

```bash
conda env create -f envs/med_chem.yml
conda activate med_chem
```

**2. Wire up the AF2 package path**

```bash
bash envs/setup_med_chem.sh
```

This writes two `.pth` files into the env's `site-packages`:
- `dl_binder_design_af2.pth` — makes `import alphafold` resolve to the modified AF2 fork
- `amylin_binder_design.pth` — makes `from src.xxx import ...` work from any working directory

Verify:
```bash
python -c "import alphafold; print(alphafold.__file__)"
python -c "from src.af2_initial_guess import load_pdb_as_initial_guess; print('OK')"
```

---

## Running the pipeline

### Step 1 — RFdiffusion backbone generation

Ten binder backbones (70–100 residues) were generated using [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion), following the flexible-peptide PPI protocol from [Liu et al., *Nature*, 2025](https://doi.org/10.1038/s41586-025-09248-9). The amylin NMR structure (PDB: 2KB8) was used as the target, starting from the sequence-input diffusion example (`examples/design_ppi_flexible_peptide.sh`).

```bash
python ../scripts/run_inference.py \
    inference.output_prefix=example_outputs/design_ppi_flexible_peptide \
    inference.input_pdb=input_pdbs/2KB8.pdb \
    'contigmap.contigs=[A1-37/0 70-100]' \
    'ppi.hotspot_res=[]' \
    inference.num_designs=10 \
    'contigmap.inpaint_str=[A1-37]'
```

Output PDBs are in `data/RFdiffusion_pdbs/`.

### Step 2 — ProteinMPNN sequence design

Each backbone was sequence-designed using [ProteinMPNN](https://github.com/dauparas/ProteinMPNN), following the multi-chain example (`examples/submit_example_2.sh`). Only chain B (the binder) was designed; chain A (amylin) was held fixed. 100 sequences were sampled per backbone at temperature 0.1.

```bash
#!/bin/bash

folder_with_pdbs="path_to_RFdiffusion_designs/"

output_dir="./outputs/"
if [ ! -d $output_dir ]; then
    mkdir -p $output_dir
fi

path_for_parsed_chains=$output_dir"/parsed_pdbs.jsonl"
path_for_assigned_chains=$output_dir"/assigned_pdbs.jsonl"
chains_to_design="B"

python ../helper_scripts/parse_multiple_chains.py \
    --input_path=$folder_with_pdbs \
    --output_path=$path_for_parsed_chains

python ../helper_scripts/assign_fixed_chains.py \
    --input_path=$path_for_parsed_chains \
    --output_path=$path_for_assigned_chains \
    --chain_list "$chains_to_design"

python ../protein_mpnn_run.py \
    --jsonl_path $path_for_parsed_chains \
    --chain_id_jsonl $path_for_assigned_chains \
    --out_folder $output_dir \
    --num_seq_per_target 100 \
    --sampling_temp "0.1" \
    --seed 37 \
    --batch_size 1
```

Output FASTAs are in `data/ProteinMPNN_fasta/`.

### Step 3 — AF2 initial guess + interface metrics

```bash
conda activate med_chem
python run_pipeline.py
```

Outputs land in `data/AF2_initial_guess_results/<RUN_ID>/`.

**Crash recovery:** set `RESUME_RUN_ID = "<RUN_ID>"` in `run_pipeline.py` to resume from where a crashed run left off. Already-completed rows are skipped and new rows appended to the existing CSV.

**Reusing AF2 outputs:** set `REUSE_RUN_DIR = "<RUN_ID>"` to skip AF2 inference entirely and re-run only the downstream metrics on existing PDBs.

### Step 4 — Tier filtering (interactive)

Open `tier_filtering.ipynb` and run the tier filter cells to produce `tier3_candidates.csv`.

Filter thresholds applied in order:

| Tier | Criterion | Cutoff |
|------|-----------|--------|
| 1 | pLDDT binder | ≥ 80 |
| 1 | Interface PAE | ≤ 10 Å |
| 2 | Buried surface area | ≥ 1000 Å² |
| 2 | Interface H-bonds | ≥ 3 |
| 2 | Interface contacts | ≥ 30 |
| 3 | SAP aggregation score | ≤ 20 |

### Step 5 — ESM-2 fitness scoring

```bash
python src/esm2_fitness.py
```

Scores each binder with ESM-2 650M pseudo-perplexity (lower = more natural sequence). Downloads the model from Hugging Face on first run (~2.6 GB). Output: `data/ESM2_results/final_ranked_wetlab_leads.csv`.

### Step 6 — Developability filter

```bash
python src/developability.py
```

Computes GRAVY hydrophobicity, net charge at pH 7.4, and a simulated HLA-DRB1 immunogenicity score. Applies safety thresholds and ranks by evolutionary fitness. Output: `data/Developability_results/ind_ready_biologics_leads.csv`.

---

## Key metrics and cutoffs

| Metric | Source | Pass threshold | Notes |
|--------|--------|---------------|-------|
| pLDDT binder | AF2 | ≥ 80 | Confidence in binder fold |
| Interface PAE | AF2 | ≤ 10 Å (filter), ≤ 5 Å (stringent) | Inter-chain positional error |
| Buried surface area | Biopython | ≥ 1000 Å² | Binding interface size |
| ddG estimated | Biopython | ≤ −30 kcal/mol | Empirical binding energy (−0.025 × BSA) |
| SAP score | Biopython | ≤ 20 | Aggregation propensity |
| ESM-2 PPL | ESM-2 650M | ≤ 10 (good), ≤ 15 (acceptable) | Sequence evolutionary fitness |
| GRAVY | Biopython | < 0.3 | Hydrophobicity; < 0 preferred |
| Charge pH 7.4 | Biopython | −8 to +5 | Net charge at physiological pH |
| HLA-DRB1 risk | PWM heuristic | < 2.5 | Immunogenicity; < 2.0 for IND stage |

> **Note on HLA score:** the current implementation is a lightweight PWM heuristic, not a validated predictor. For IND-stage work, replace with [NetMHCIIpan](https://services.healthtech.dtu.dk/service.php?NetMHCIIpan-4.3) or the IEDB T-cell epitope tool.

---

## Known issues

- **OpenMP conflict on macOS:** PyTorch and TensorFlow each ship their own `libomp.dylib`. `src/esm2_fitness.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` automatically before importing torch.
- **`binder_seq` missing from CSV:** if `run_pipeline.py` crashed before writing sequences, recover them from the corresponding `ProteinMPNN_fasta/*.fa` by matching `sample=N` in the FASTA headers.
