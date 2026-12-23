# ProteinCage

**Modular pipeline for designing self-assembling protein nanocages from symmetry groups.**

ProteinCage takes a target point-group symmetry (tetrahedral, octahedral, or icosahedral) and outputs a ranked list of designed protein sequences predicted to self-assemble into symmetric nanocages, complete with structural models, interface metrics, and visualizations.

> Architecture inspired by [ProteinD](https://github.com/karth-vader/ProteinD), which designs single-chain protein binders. ProteinCage extends the concept to multi-chain self-assembling symmetric nanocages.

---

## Where this came from

I built this in April 2026, a month after joining the Yang / Baker Lab at UW Materials Science and the
Institute for Protein Design, and right after [ProteinD](https://github.com/karth-vader/ProteinD), which
designs single-chain binders against PD-L1.

The course that made it make sense was **CHEM 532/432, Graduate Advanced Biochemistry**. That is where I
learned to treat a protein as chemistry rather than as a shape: which interactions actually hold a fold
together, what a residue is doing at an interface, why a contact is favourable or not. Before it I could read a
structure; after it I could ask why a particular interface should exist at all.

That changed what I thought the hard part of cage design was. Coming out of ProteinD my instinct was that the
difficulty was the search, finding sequences the predictor likes. CHEM 532/432 pushed me toward the opposite
view, which is the one this pipeline is built around: **the monomer folding and the inter-subunit interface are
two separate chemical problems, and a design can satisfy either one while failing the other.** That is why
scoring here is a distinct stage from design, and why the interface metrics (buried surface area, hydrogen
bonds across the interface) are computed on the assembly rather than inferred from the monomer.

Being at the Institute for Protein Design is also why ProteinMPNN is the default designer rather than something
I wrote myself. It seemed worth learning the tool the people around me built, and then asking what it does not
tell you.

### What I would still want to try

The clearly open parts, and what I would reach for someone else's published work to fill:

- a different sequence designer at stage 4, scored by the same interface metrics, to see how much the ranking
  depends on the designer
- a folding or assembly predictor in place of ESMFold, since ESMFold folds single chains and cannot by itself
  say an assembly forms
- a published scoring function beside my buried-surface-area and hydrogen-bond counts, to see whether two
  metrics rank the same designs the same way
- a published cage as a test case the pipeline has to reproduce before I trust it on a new one

### Honest state

The pipeline stages are real and tested. The worked example committed here is **demo mode**: the sequences are
`mock_design_*` from the Chou-Fasman fallback designer, not ProteinMPNN, and every `mean_plddt` is null because
ESMFold validation was skipped. So what this repository currently shows is the pipeline, not a design result.
Nothing here has been made or tested in a lab.

### Sequence-level scoring, and what the two tables each answer

The interface metrics in `rankings.csv` are computed from the assembly PDB, and every design in a run shares one
backbone, so all three demo-mode designs receive the same composite score of 0.2512, the same BSA of 384.0 and
the same 108 hydrogen bonds. That is correct arithmetic and a dead end as a ranking: the table carries no
sequence information, so it cannot put any two sequences in an order.

`sequence_likelihood.csv` adds the first score that depends on the sequence itself: the mean ESM-2
log-probability per residue, with each 1080-residue entry split back into its twelve 90-residue chains. It is
scored beside three controls, all through the same code path:

| set | n | mean log-prob per residue (95% CI) |
|---|---|---|
| natural chains, 85-95 aa, UniProt reviewed | 20 | **-0.414** (-0.436, -0.391) |
| demo-mode fallback chains | 36 | -0.585 (-0.591, -0.580) |
| the same chains, residues shuffled | 36 | -0.587 (-0.593, -0.582) |
| residues drawn uniformly from the 20 | 36 | -0.583 (-0.589, -0.576) |

Headline run: `facebook/esm2_t12_35M_UR50D`, wild-type marginals, per-chain, 10,000-resample bootstrap over
chains (not residues, which are not independent within a chain).

Two things follow, and only two. The score works: natural chains beat uniform-random residues by 0.169
(0.146, 0.192), an interval excluding zero. And the demo-mode sequences sit at the random floor: their gap to
uniform-random is -0.003 (-0.011, +0.006), and to their own shuffles 0.002 (-0.006, +0.010), neither
distinguishable from nothing. That is what a Chou-Fasman fallback should produce, since it samples each position
from a propensity table with no sequence context, and it is a statement about demo mode rather than about
ProteinMPNN, which did not write these sequences.

Every value picked by hand was varied, and the ordering survived all of it: checkpoints 35M, 150M and 650M;
wild-type marginals and masked marginals; a second, independently queried natural reference set; trimming five
residues from each end; a different shuffle seed. Naturals beat random with an interval excluding zero in all
nine runs, and the fallback chains stayed indistinguishable from random in eight of the nine. Scoring the
1080-residue concatenation instead of the chains moves the number from -0.585 to -0.531, which is why chains are
what gets scored: the concatenation shows the model eleven chain junctions that no protein has.

What cannot be done here: compare the two rankings. A rank correlation between the geometric composite and the
sequence score is undefined on this example, because the geometric score is constant across all three designs.
That comparison needs a backbone that varies per design, or per-design side-chain repacking, neither of which
this example has.

Reproduce with `python scripts/score_sequence_likelihood.py` (headline run, under a minute) or
`--all-variants` (all nine, about 15 minutes, most of it the masked-marginal passes). Needs `transformers` and
a checkpoint download. Nothing in `rankings.csv`, `interface_scores.json`, `pipeline_summary.json` or
`designed_sequences.fasta` is read for writing or regenerated.

---

### What went wrong

Two things, and both of them had been sitting in this repository looking like results.

**The ranking table could never rank anything.** `rankings.csv` is sorted, numbered and named like a
ranking, and for every design in a run it holds the same composite score, the same buried surface area
and the same hydrogen bond count. The reason is in a comment in `interface_metrics.py` that has been
there since the first commit: the metrics are computed from the assembly, all designs in a run share
one backbone, and sequence-specific effects would need side-chain repacking. So the comment was
honest and the output file was not, because nothing in the file or the README said that sorting it
was meaningless. I found this by trying to correlate it against a second score and discovering the
correlation was undefined.

**The worked example looks like a design result and is not one.** The sequences in it come from the
Chou-Fasman fallback designer rather than ProteinMPNN, and every `mean_plddt` is null because ESMFold
validation was skipped. Adding a score that depends on sequence is what made the consequence visible:
those sequences sit at the uniform-random floor, which is what a propensity table with no sequence
context should produce. The pipeline was fine. The example was being read as evidence for it.

What I take from both: a file that is shaped like a result gets read as one, whatever a comment in the
source says. The check that caught the first problem was asking a second method to agree with the
first, and the check that caught the second was scoring against a control I expected to lose.

### What I think comes out of this

The idea I actually want to test is the one CHEM 532/432 pushed me toward, that monomer folding and
the inter-subunit interface are separate chemical problems. The pipeline is built around that split,
and so far nothing here has tested it, because the committed example cannot distinguish the two. What
would test it is a backbone that varies per design, so that a geometric score and a sequence score
each have something to rank, and then asking where the two disagree. A design both scores like is not
interesting. A design the interface metrics like and a language model does not is the case worth
looking at, and it is the case this repository was built to find.

Two honest limits on that ambition. ESMFold folds single chains, so nothing in this pipeline can
currently say an assembly forms, which is the thing the whole project is about. And no cage here has
been made, so every score is a prediction scored against another prediction.

## Background

Protein nanocages are hollow, shell-like protein assemblies built from multiple identical subunits arranged with rotational symmetry. Nature uses them for viral capsids (icosahedral symmetry), ferritin iron-storage shells (octahedral), and enzyme microcompartments. Engineered nanocages have applications in:

- **Vaccine scaffolds** — multivalent antigen presentation, arranged the way a viral particle arranges it
- **Drug delivery** — encapsulation of cytotoxic payloads with tumor-targeting ligands on the exterior surface
- **Biosensors** — orientation-controlled enzyme display for cascaded catalysis
- **Synthetic biology** — modular building blocks for larger materials

Successful cage design requires satisfying two geometric constraints simultaneously: the monomer must fold correctly in isolation, and symmetric assemblies of that monomer must form stable inter-subunit interfaces. This pipeline addresses both constraints computationally.

---

## Pipeline Overview

```
Input: symmetry type (tetrahedral | octahedral | icosahedral)

  ┌──────────────────────────────────────────────────────────┐
  │  Stage 1: Symmetry Generation                            │
  │  → rotation matrices, translation vectors, subunit pos.  │
  └──────────────────────┬───────────────────────────────────┘
                         │
  ┌──────────────────────▼───────────────────────────────────┐
  │  Stage 2: Backbone Generation                            │
  │  → idealized α-helix bundle monomer PDB                  │
  └──────────────────────┬───────────────────────────────────┘
                         │
  ┌──────────────────────▼───────────────────────────────────┐
  │  Stage 3: Assembly Building                              │
  │  → symmetry-expanded multi-chain cage PDB                │
  │  → clash filter, contact filter, area filter             │
  └──────────────────────┬───────────────────────────────────┘
                         │
  ┌──────────────────────▼───────────────────────────────────┐
  │  Stage 4: Sequence Design                                │
  │  → ProteinMPNN (full run) or Chou-Fasman mock (demo)     │
  │  → designed_sequences.fasta                              │
  └──────────────────────┬───────────────────────────────────┘
                         │
  ┌──────────────────────▼───────────────────────────────────┐
  │  Stage 5: Folding Validation                             │
  │  → ESMFold API → predicted monomer PDB                   │
  │  → RMSD alignment to backbone, mean pLDDT                │
  └──────────────────────┬───────────────────────────────────┘
                         │
  ┌──────────────────────▼───────────────────────────────────┐
  │  Stage 6: Interface Scoring                              │
  │  → BSA, H-bonds, shape complementarity, packing          │
  │  → composite score, ranked CSV                           │
  └──────────────────────────────────────────────────────────┘

Output: ranked designs with sequences, structures, and scores
```

---

## Installation

### Option A: pip (editable install)

```bash
git clone https://github.com/karth-vader/ProteinCage.git
cd ProteinCage
pip install -e ".[app,dev]"
```

### Option B: conda environment

```bash
git clone https://github.com/karth-vader/ProteinCage.git
cd ProteinCage
conda env create -f environment.yml
conda activate proteincage
pip install -e .
```

### GPU support

ProteinMPNN uses PyTorch. If a CUDA-capable GPU is present, it is detected automatically:

```python
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

No manual GPU configuration is needed.

### ProteinMPNN (optional, for full-quality design)

ProteinMPNN is not pip-installable. Install it into the `vendor/` directory:

```bash
git clone --depth 1 https://github.com/dauparas/ProteinMPNN vendor/ProteinMPNN
```

Or let the pipeline install it automatically by setting `design.use_mock: false` in `config.yaml` and running with `--symmetry`.

---

## Quick Start

### Demo mode (no dependencies except NumPy/SciPy/pandas, ~1-2 min on CPU)

```bash
python run_pipeline.py --symmetry tetrahedral --demo
```

This generates 3 sequences using the Chou-Fasman mock designer and skips ESMFold validation. Results are written to `outputs/tetrahedral/`.

### Full run

```bash
# Full tetrahedral run with ProteinMPNN + ESMFold validation
python run_pipeline.py --symmetry tetrahedral

# Octahedral cage
python run_pipeline.py --symmetry octahedral

# Icosahedral (60 subunits — larger files)
python run_pipeline.py --symmetry icosahedral

# Custom config
python run_pipeline.py --symmetry tetrahedral --config my_config.yaml

# Skip validation if ESMFold API is down
python run_pipeline.py --symmetry tetrahedral --skip-validation
```

### Streamlit dashboard

```bash
streamlit run apps/streamlit_app.py
```

### Jupyter notebook walkthrough

```bash
jupyter notebook notebooks/walkthrough.ipynb
```

---

## Full Usage

```
Usage: run_pipeline.py [OPTIONS]

  ProteinCage: design self-assembling protein nanocages from symmetry groups.

Options:
  --symmetry [tetrahedral|octahedral|icosahedral]
                                  Point-group symmetry for the nanocage.
                                  [required]
  --demo                          Demo mode: 3 sequences, mock design, no
                                  ProteinMPNN required.
  --config PATH                   Path to the YAML configuration file.
                                  [default: config.yaml]
  --output-dir PATH               Root directory for pipeline outputs.
                                  [default: outputs]
  --skip-validation               Skip ESMFold folding validation (Stage 5).
  -v, --verbose                   Enable DEBUG-level logging.
  --help                          Show this message and exit.
```

---

## Configuration

All parameters are controlled via `config.yaml`:

```yaml
symmetry:
  cage_radius: 50.0          # Å — distance from cage centre to each subunit

backbone:
  helix_length: 30           # residues per helix
  num_helices: 3
  bundle_radius: 8.0         # Å — radial offset of each helix in the bundle

assembly:
  clash_cutoff: 2.0          # Å — minimum allowed inter-chain atom distance
  min_interface_area: 400.0  # Å² — minimum buried surface area
  min_interface_contacts: 5  # minimum inter-chain contacts (within 8 Å)

design:
  sequences_cpu: 8           # sequences generated on CPU
  sequences_gpu: 80          # sequences generated on GPU
  use_mock: false            # set true to force mock designer

validation:
  rmsd_threshold: 2.5        # Å — maximum CA RMSD to pass
  plddt_threshold: 70.0      # minimum mean pLDDT to pass
  api_retries: 3
  api_timeout: 60            # seconds

scoring:
  weights:
    bsa: 0.4
    shape_complementarity: 0.3
    hbonds: 0.2
    packing: 0.1
```

---

## Output Files

All outputs are written to `outputs/<symmetry_type>/`:

| File | Description |
|---|---|
| `monomer_backbone.pdb` | Idealized helix bundle backbone (Chain A, B, C, …) |
| `assembled_cage.pdb` | Full multi-chain cage (Chains A–L for tetrahedral) |
| `designed_sequences.fasta` | All designed sequences |
| `predicted_structures/` | ESMFold-predicted PDB per sequence |
| `pending_validation/` | Sequences saved when API was unavailable |
| `interface_scores.json` | Per-design metrics (BSA, H-bonds, Sc, packing) |
| `rankings.csv` | All designs sorted by composite score |
| `pipeline_summary.json` | Pipeline run metadata |

---

## Project Structure

```
ProteinCage/
├── README.md
├── requirements.txt
├── environment.yml
├── config.yaml
├── run_pipeline.py               ← main CLI entry point
├── setup.py
│
├── protein_cage/
│   ├── symmetry/
│   │   └── symmetry_generator.py ← Stage 1
│   ├── backbone/
│   │   └── helix_bundle_generator.py  ← Stage 2
│   ├── assembly/
│   │   ├── build_assembly.py    ← Stage 3
│   │   └── clash_filter.py
│   ├── design/
│   │   ├── proteinmpnn_runner.py ← Stage 4 (full)
│   │   └── mock_designer.py     ← Stage 4 (fallback)
│   ├── validation/
│   │   └── esmfold_validator.py ← Stage 5
│   ├── scoring/
│   │   └── interface_metrics.py ← Stage 6
│   ├── visualization/
│   │   └── structure_viewer.py
│   └── pipeline/
│       └── runner.py            ← orchestrator
│
├── vendor/
│   └── ProteinMPNN/             ← cloned from GitHub (gitignored)
│
├── apps/
│   └── streamlit_app.py         ← interactive dashboard
│
├── notebooks/
│   └── walkthrough.ipynb
│
├── examples/
│   └── tetrahedral_cage/        ← pre-generated outputs
│       ├── monomer_backbone.pdb
│       ├── assembled_cage.pdb
│       ├── sequences.fasta
│       └── interface_scores.json
│
├── tests/
│   ├── test_symmetry.py
│   ├── test_backbone.py
│   ├── test_assembly.py
│   └── test_scoring.py
│
├── data/                        ← auto-created, gitignored
└── outputs/                     ← auto-created, gitignored
```

---

## Running Tests

```bash
# All tests (no GPU, no ProteinMPNN, no ESMFold API required)
pytest tests/ -v

# Single module
pytest tests/test_symmetry.py -v
```

The test suite covers:
- Symmetry: orthogonality, determinant, group order, JSON round-trip
- Backbone: atom count, chain labels, CA z-rise, PDB validity
- Assembly: clash detection, contact counting, chain ID mapping
- Scoring: metric ranges, composite score formula, CSV output sorting
- Sequence likelihood: chain splitting, controls, log-probability arithmetic, bootstrap intervals

---

## Limitations

This is a research prototype. Known limitations:

1. **Backbone is procedural, not physics-based.** The helix bundle is built from ideal geometry. Real cage design requires atom-level force-field refinement or diffusion-based backbone generation (RFdiffusion).

2. **Sequence design on the monomer, not the cage.** Full ProteinMPNN runs on the assembled cage PDB, but side-chain packing and energy minimisation are not performed. A Rosetta FastRelax or OpenMM energy minimisation step would improve sequence quality.

3. **Folding validation is monomer-only.** ESMFold predicts the fold of the isolated chain. Predicting whether the full cage assembles requires MD simulation or a co-folding model.

4. **No molecular dynamics.** Thermal stability and assembly kinetics are not computed.

5. **Interface scoring uses geometric proxies.** BSA is estimated from atom counts, not a full SASA solver. Shape complementarity uses normal-vector correlation rather than the rigorous Lawrence–Colman Sc metric.

---

## References

- **RFdiffusion**: Watson et al. (2023). *De novo design of protein structure and function with RFdiffusion.* Nature.
- **ProteinMPNN**: Dauparas et al. (2022). *Robust deep learning-based protein sequence design using ProteinMPNN.* Science.
- **ESMFold**: Lin et al. (2023). *Evolutionary-scale prediction of atomic-level protein structure with a language model.* Science.
- **Chou & Fasman** (1974). *Prediction of protein conformation.* Biochemistry.
- **ProteinD** (inspiration): [github.com/karth-vader/ProteinD](https://github.com/karth-vader/ProteinD)

---

## License

MIT
