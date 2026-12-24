# FDP: Universal machine-learning interatomic potentials on lanthanide ternaries

Code and data for the manuscript

> **Reference Conventions and Starting Structures Affect the Apparent Accuracy of Universal Interatomic Potentials for Lanthanide Ternaries**
> Jungko Moni Chakma, Md. Mynul Hasan, Mohammad Asaduzzaman Chowdhury
> Department of Mechanical Engineering, Dhaka University of Engineering and Technology (DUET), Gazipur, Bangladesh

We compare five universal machine-learning interatomic potentials (uMLIPs) with DFT formation energies for ternary compounds of a lanthanide (F), a d-block metal (D) and a p-block anion (P).

- **Screening set:** 945 structures (913 compositions) relaxed with all five models.
- **DFT reference set:** 82 of these 945, computed with Materials Project settings. The other 863 have no DFT reference and are used only to measure how much the models disagree with one another.

Each model is evaluated in two ways on the 82 compounds:

1. **Relaxed from the prototype:** the structure is built by substitution into a parent structure and relaxed with the model.
2. **Single point at the DFT geometry:** the model computes the energy of the DFT-relaxed structure without moving any atom.

## Repository contents

| File | Content |
|---|---|
| `CHGNet_(ideal_code,_formation_energy,_force_and_phonon).ipynb` | Prototype relaxation with CHGNet |
| `MACE_MP_0_(ideal_code,_formation,_force,_phonon).ipynb` | Prototype relaxation with MACE-MP-0 |
| `MatterSim_v1_5M_(Ideal_Code,_Formation,_Phonon_and_Force).ipynb` | Prototype relaxation with MatterSim-v1-5M |
| `GRACE_3L_OAM_L_(idealcode,_formation+phonon+force).ipynb` | Prototype relaxation with GRACE-3L-OAM-L |
| `PET_OAM_XL_(Ideal_code,_Formation+Force+phonon).ipynb` | Prototype relaxation with PET-OAM-XL |
| `FDP_single_point_DFT_geometry.ipynb` | Single points at the DFT geometry, all five models |
| `Combinations.csv` | The 967 candidate structures |
| `cifs.zip` | 37 parent structures from the Materials Project |
| `mp_reference_structures.zip` | Elemental structures from the Materials Project for ten elements |
| `Structures_POSCAR_82.zip` | The 82 DFT-relaxed structures |
| `FDP_82_single_point_DFT_geometry.csv` | Results of the single-point notebook |
| `Supplementary_Data_1.xlsx` | uMLIP formation energies of the 945 screening structures |
| `Supplementary_Data_2.xlsx` | DFT and uMLIP formation energies of the 82 compounds, relaxed from the prototype |
| `Supplementary_Data_2_DFT_geometry.xlsx` | DFT and uMLIP formation energies of the 82 compounds, single points at the DFT geometry |

## Models

| Model | Checkpoint | Training data | Energy convention |
|---|---|---|---|
| CHGNet | default pretrained release of `chgnet` (v0.3.0) | MPtrj | MP2020-corrected |
| MACE-MP-0 | `medium`, float64 | MPtrj | uncorrected |
| MatterSim-v1-5M | `MatterSim-v1.0.0-5M.pth` | In-house PBE/PBE+U data generated with pymatgen MPRelaxSet | uncorrected |
| GRACE-3L-OAM-L | `GRACE-3L-OMAT-large-ft-AM` | Pretrained on OMat24, fine-tuned on sAlex + MPtrj | uncorrected |
| PET-OAM-XL | `pet-oam-xl`, version 1.0.0 | Pretrained on OMat24, fine-tuned on sAlex + MPtrj | uncorrected |

**Compare each model with the reference that matches its energy convention.** At the DFT geometry, the mean absolute errors are 0.020 to 0.057 eV/atom against the matching reference and 0.259 to 0.295 eV/atom against the other one.

## Installation

The notebooks were written for Google Colab with a GPU runtime and Python 3.12. Python 3.13 and newer break part of the stack. Run each model in its own session, because their PyTorch and TensorFlow requirements conflict. The prototype-relaxation notebooks also need:

```bash
pip install pymatgen ase phonopy seekpath pandas numpy
```

### CHGNet

```bash
pip install chgnet
```

```python
import torch
from chgnet.model.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHGNET_CALC = CHGNetCalculator(model=CHGNet.load(), use_device=DEVICE)
```

### MACE-MP-0

```bash
pip install mace-torch
```

```python
import torch
from mace.calculators import mace_mp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MACE_CALC = mace_mp(model="medium", default_dtype="float64", device=DEVICE)
```

### MatterSim-v1-5M

```bash
pip install --upgrade torch torchvision torchaudio
pip install --upgrade torch_geometric
pip install mattersim
```

```python
import torch
from mattersim.forcefield import MatterSimCalculator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MATTERSIM_CALC = MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device=DEVICE)
```

### GRACE-3L-OAM-L

```bash
pip install tensorpotential "tensorflow[and-cuda]<=2.20" tf_keras
```

```python
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"     # must be set before TensorFlow is imported
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from tensorpotential.calculator import grace_fm
GRACE_CALC = grace_fm("GRACE-3L-OMAT-large-ft-AM", mode="uniform")
```

`GRACE-3L-OMAT-large-ft-AM` is the full name of GRACE-3L-OAM-L. Check that TensorFlow sees the GPU (`tf.config.list_physical_devices("GPU")`) before starting.

### PET-OAM-XL

```bash
pip install upet "nvalchemi-toolkit-ops==0.3.0"
```

`nvalchemi-toolkit-ops` passes a float `max_neighbors` to `torch.full`, which fails with `full(): argument 'size' must be tuple of ints, but got float`. The notebooks fix this by inserting `max_neighbors = int(max_neighbors)` into `nvalchemiops/.../naive.py`. In the PET notebook, run that cell, restart the runtime, and then build the calculator:

```python
from upet.calculator import UPETCalculator

DEVICE = "cuda"    # "cpu" if no GPU
PET_CALC = UPETCalculator(model="pet-oam-xl", version="1.0.0", device=DEVICE)
```

If the model runs out of GPU memory, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Part 1: Relaxation from the prototype

All five notebooks use the same parent structures, optimizer, force criterion, substitution rule and formation-energy definition.

1. **Inputs.** Upload `cifs.zip` and the candidate CSV.
2. **Relax the parents** with the model under test: FIRE with `FrechetCellFilter`, full cell relaxation, `fmax = 0.005 eV/Å`, up to 500 steps (1000 for GRACE-3L-OAM-L).
3. **Index the templates** by reduced stoichiometry `(F, D, P)` and crystal system (`SpacegroupAnalyzer`, `symprec = 1e-2`).
4. **Build the candidates** by substituting F, D and P into the parent with the matching key. Rows with no matching parent are skipped and logged.
5. **Relax the candidates** with the same optimizer and `fmax = 0.005 eV/Å`, up to 500 steps.
6. **Relax the elemental references** with the same model (see [Elemental references](#elemental-references)).
7. **Rescue pass.** Candidates with a final force above 0.010 eV/Å continue from their current geometry for up to 2000 more steps.
8. **Compute the formation energies** (see [Formation energy](#formation-energy)).

The PET-OAM-XL notebook does not contain the parent relaxation cell. It loads the parents already relaxed with PET-OAM-XL from a saved `relaxed_seeds.zip`.

Large sets were run in batches. The notebooks include restore and bypass cells that reload saved structures, logs or reference energies from earlier sessions. Skip these cells on a fresh run, except the PET-OAM-XL parent cell described above.

### Convergence

Convergence is judged from the final maximum atomic force, not from the optimizer's `converged()` flag, because that flag reports on the filtered degrees of freedom.

| Tier | Final maximum force | Use |
|---|---|---|
| `converged_strict` | ≤ 0.005 eV/Å | kept |
| `near_converged` | ≤ 0.010 eV/Å | kept |
| `unconverged` | > 0.010 eV/Å | excluded from all statistics |

## Part 2: Single points at the DFT geometry

`FDP_single_point_DFT_geometry.ipynb` evaluates each model on the 82 DFT-relaxed structures. The DFT and uMLIP energies then refer to the same structure, so the difference between them does not include the energy of a different polymorph or of the model's own relaxation.

### How to run

Run the notebook once per model, in a fresh runtime each time.

1. Set `MODEL` in Cell 1 to `"PET"`, `"GRACE"`, `"MACE"`, `"MatterSim"` or `"CHGNet"`.
2. Provide `Structures_POSCAR_82.zip` and `mp_reference_structures.zip`. The notebook asks for them if they are not in the working folder.
3. Run all cells.
4. The results are written to `/content/fdp_single_point`. Download this folder before you close the runtime, because it is deleted with the runtime. To merge the five models, put the five `sp_<MODEL>.csv` files and `structures_82_info.csv` in the same folder and run Cell 7.

### What each cell does

| Cell | Action |
|---|---|
| 1 | Selects the model and the input files |
| 2 | Installs the packages of that model only |
| 3 | Builds the calculator with the same checkpoint as in Part 1. If the model does not load, the run stops |
| 4 | Reads the 82 structures and checks that each file is readable and that its composition matches its name |
| 5 | Relaxes the elemental references with the same protocol as in Part 1. If the saved reference file from Part 1 is supplied, the two sets are compared and differences above 1 meV/atom are reported |
| 6 | Computes one single-point energy per compound |
| 7 | Merges the finished models into one CSV |

### Protocol

- The structures are the final VASP `CONTCAR` files, read without modification.
- Atomic positions and cell are fixed. After each calculation, the notebook checks that neither has changed.
- Only the elemental references are relaxed.
- The largest atomic force at the DFT geometry is also recorded. It shows how far the DFT structure is from the model's own minimum and is not a convergence criterion.

### Output

`FDP_82_single_point_DFT_geometry.csv` has one row per compound. `<MODEL>` is `PET`, `GRACE`, `MACE`, `MatterSim` or `CHGNet`.

| Column | Meaning |
|---|---|
| `compound` | Chemical formula |
| `n_atoms` | Number of atoms in the DFT cell |
| `sg_DFT_symprec_0p1`, `sg_DFT_symprec_0p01` | Space group of the DFT structure at a tolerance of 0.1 and 0.01 Å |
| `E_form_<MODEL>_eV_per_atom` | Formation energy (eV/atom) |
| `E_total_<MODEL>_eV` | Total energy of the cell (eV) |
| `fmax_<MODEL>_eV_per_A` | Largest atomic force at the DFT geometry (eV/Å) |
| `input_status` | `ok` if the structure file passed the checks |

CHGNet values are on the MP2020-corrected scale. The other four models are on the uncorrected scale.

## Elemental references

- Each element is relaxed with the model under test to `fmax = 0.005 eV/Å` within 2000 steps, so no model is scored against another model's elemental energies.
- Starting structures come from the ASE bulk library, except for the ten elements B, C, N, O, P, S, Se, Mn, La and Sm. These use the Materials Project structure with an energy above the hull of zero, supplied as `<Element>.vasp` or `<Element>.cif` in `mp_reference_structures`.
- If a file is missing from that folder, the notebooks can fall back to the ASE structure. Check that all ten files are present.
- N and O are relaxed at fixed cell. All other elements are relaxed with full cell freedom.

## Formation energy

```
E_form = [E_total − Σ n_i μ_i] / N_atoms
```

`μ_i` is the model's own reference energy per atom of element `i`, `n_i` the number of atoms of that element and `N_atoms` the number of atoms in the cell.

## DFT reference

The 82 compounds were computed with VASP (PAW) using Materials Project settings:

- PBE, with PBE+U (Dudarev) only for oxides of the d-block metals that have Materials Project U values.
- 520 eV cutoff, spin-polarized, `LASPH = .TRUE.`, `LMAXMIX = 6`.
- Relaxation to 0.01 eV/Å, followed by a static run with the tetrahedron method.
- k-point density of at least 1333 k-points per reciprocal atom.
- The 4f shell is in the valence for La, Ce, Eu and Gd and frozen in the core for the other lanthanides, with Yb_2 for Yb.

Sixty-two compounds started from their Materials Project structure. The other 20 have no Materials Project entry with the same formula and crystal system and started from a substituted parent. Full settings are in the Methods section of the manuscript.

## Data files

**`Combinations.csv`** has one row per candidate structure. The main columns are:

| Column | Meaning |
|---|---|
| `structure_id` | Unique ID, for example `CeNiO4__orthorhombic` |
| `F`, `D`, `P` | Lanthanide, d-block metal, anion |
| `stoich_F`, `stoich_D`, `stoich_P` | Reduced stoichiometry |
| `polymorph` | Crystal system of the parent |

**Supplementary Data 1** contains the formation energies of the 945 screening structures from all five models. Of the 967 candidates, 22 were removed: 11 had no CHGNet prediction and 11 had non-physical MACE-MP-0 energies (|E_form| > 5 eV/atom).

**Supplementary Data 2** contains the DFT and uMLIP formation energies of the 82 compounds, with uncorrected and MP2020-corrected DFT references on the Yb_2 and Yb_3 bases. One workbook holds the uMLIP energies relaxed from the prototype and the other holds the single points at the DFT geometry.

## Additional modules (not used in the manuscript)

The five prototype-relaxation notebooks also contain a force benchmark on rattled structures and phonon calculations with phonopy. Their results are not reported in the manuscript.

## Archive

An archived copy of the code and data is available on Figshare: https://doi.org/10.6084/m9.figshare.34057440

## Citation

If you use this code or data, please cite the manuscript (reference to be added on publication).

## Contact

Md. Mynul Hasan, hasanmynul2222.mh@gmail.com
