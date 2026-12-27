# FDP: Universal machine-learning interatomic potentials on lanthanide ternaries
 
Code and data for the manuscript:
 
**Reference Conventions and Starting Structures Affect the Apparent Accuracy of Universal Interatomic Potentials for Lanthanide Ternaries**
 
Jungko Moni Chakma, Md. Mynul Hasan, Mohammad Asaduzzaman Chowdhury
 
Department of Mechanical Engineering, Dhaka University of Engineering and Technology (DUET), Gazipur, Bangladesh
 
## Overview
 
We compare five universal machine-learning interatomic potentials (uMLIPs) with DFT formation energies for ternary compounds of a lanthanide (F), a d-block metal (D) and a p-block anion (P).
 
- **Screening set:** 945 structures (913 compositions) relaxed with all five models.
- **DFT set:** 82 of these 945. The other 863 have no DFT reference.
 
Each model is evaluated in two ways on the 82 compounds:
 
1. **Relaxed from the prototype:** the structure is built by substitution into a parent structure and relaxed with the model.
2. **Single point at the DFT geometry:** the model computes the energy of the DFT-relaxed structure without moving any atom.
 
## Files
 
| File | Content |
|---|---|
| `CHGNet_(ideal_code,_formation_energy,_force_and_phonon).ipynb` | Relaxation from the prototype, CHGNet |
| `MACE_MP_0_(ideal_code,_formation,_force,_phonon).ipynb` | Relaxation from the prototype, MACE-MP-0 |
| `MatterSim_v1_5M_(Ideal_Code,_Formation,_Phonon_and_Force).ipynb` | Relaxation from the prototype, MatterSim-v1-5M |
| `GRACE_3L_OAM_L_(idealcode,_formation+phonon+force).ipynb` | Relaxation from the prototype, GRACE-3L-OAM-L |
| `PET_OAM_XL_(Ideal_code,_Formation+Force+phonon).ipynb` | Relaxation from the prototype, PET-OAM-XL |
| `FDP_single_point_DFT_geometry.ipynb` | Single points at the DFT geometry, all five models |
| `Combinations.csv` | The 967 candidate structures |
| `cifs.zip` | 37 parent structures from the Materials Project |
| `mp_reference_structures.zip` | Elemental structures from the Materials Project for ten elements |
| `82_DFT_relaxed_structure.zip` | The 82 DFT-relaxed structures (VASP CONTCAR) |
| `FDP_82_single_point_DFT_geometry.csv` | Results of the single-point notebook |
| `Supplementary Data 1.xlsx` | uMLIP formation energies of the 945 screening structures |
| `Supplementary_Data_2.xlsx` | DFT and uMLIP formation energies of the 82 compounds, relaxed from the prototype |
| `Supplementary_Data_2_DFT_geometry.xlsx` | DFT and uMLIP formation energies of the 82 compounds, single points at the DFT geometry |
 
## Models
 
| Model | Checkpoint | Training data | Energy convention |
|---|---|---|---|
| CHGNet | v0.3.0 (default) | MPtrj | MP2020-corrected |
| MACE-MP-0 | medium, float64 | MPtrj | uncorrected |
| MatterSim-v1-5M | MatterSim-v1.0.0-5M.pth | Its own PBE/PBE+U dataset | uncorrected |
| GRACE-3L-OAM-L | GRACE-3L-OMAT-large-ft-AM | OMat24, then sAlex + MPtrj | uncorrected |
| PET-OAM-XL | pet-oam-xl, version 1.0.0 | OMat24, then sAlex + MPtrj | uncorrected |
 
Compare each model with the reference that matches its energy convention. At the DFT geometry, the mean absolute errors are 0.017 to 0.055 eV/atom against the matching reference and 0.258 to 0.294 eV/atom against the other one.
 
## Installation
 
The notebooks were written for Google Colab with a GPU and Python 3.12. Run each model in its own session, because their package requirements conflict.
 
| Model | Install command |
|---|---|
| All | `pip install pymatgen ase phonopy seekpath pandas numpy` |
| CHGNet | `pip install chgnet` |
| MACE-MP-0 | `pip install mace-torch` |
| MatterSim-v1-5M | `pip install --upgrade torch torchvision torchaudio torch_geometric` and then `pip install mattersim` |
| GRACE-3L-OAM-L | `pip install tensorpotential "tensorflow[and-cuda]<=2.20" tf_keras` |
| PET-OAM-XL | `pip install upet "nvalchemi-toolkit-ops==0.3.0"` |
 
For PET-OAM-XL, run the cell that patches `naive.py`, restart the runtime, and then build the calculator.
 
## Part 1: Relaxation from the prototype
 
1. Upload `cifs.zip` and `Combinations.csv`.
2. Relax the parent structures with the model (FIRE with FrechetCellFilter, fmax = 0.005 eV/A, up to 500 steps, or 1000 for GRACE-3L-OAM-L).
3. Build the candidates by substituting F, D and P into the parent with the same stoichiometry and crystal system.
4. Relax the candidates (fmax = 0.005 eV/A, up to 500 steps).
5. Continue structures with a final force above 0.010 eV/A for up to 2000 more steps.
6. Relax the elemental references and compute the formation energies.
 
Structures with a final force above 0.010 eV/A are excluded from all statistics. The PET-OAM-XL notebook loads its relaxed parent structures from a saved file (`relaxed_seeds.zip`) and does not contain the parent relaxation cell.
 
## Part 2: Single points at the DFT geometry
 
Run `FDP_single_point_DFT_geometry.ipynb` once per model, in a fresh runtime each time.
 
1. Set `MODEL` in Cell 1 to PET, GRACE, MACE, MatterSim or CHGNet.
2. Provide `82_DFT_relaxed_structure.zip` and `mp_reference_structures.zip`.
3. Run all cells and download the folder `/content/fdp_single_point` before you close the runtime.
4. To merge the models, put the five result files in the same folder and run the last cell.
 
The atoms and cells of the compounds are never moved. Only the elemental references are relaxed. In the output, CHGNet values are on the MP2020-corrected scale and the other four models are on the uncorrected scale.
 
## Elemental references and formation energy
 
Each model uses its own elemental energies, relaxed to fmax = 0.005 eV/A. Starting structures come from the ASE bulk library, except for B, C, N, O, P, S, Se, Mn, La and Sm, which use the Materials Project structure. N and O are relaxed at fixed cell.
 
    E_form = (E_total - sum of n_i * mu_i) / N_atoms
 
Here mu_i is the reference energy per atom of element i, and n_i is the number of atoms of that element.
 
## DFT settings
 
VASP (PAW) with Materials Project settings: PBE, with PBE+U only for oxides of the d-block metals that have Materials Project U values, 520 eV cutoff and spin polarization. The 4f shell is in the valence for La, Ce, Eu and Gd and frozen in the core for the other lanthanides, with Yb_2 for Yb. Full settings are given in the Methods section of the manuscript.
 
## Notes on the data
 
- Of the 967 candidates, 22 were removed: 11 had no CHGNet prediction and 11 had non-physical MACE-MP-0 formation energies (absolute value above 5 eV/atom).
- Supplementary Data 2 gives the DFT references with and without the MP2020 correction, on the Yb_2 and Yb_3 bases.
- The relaxation notebooks also contain force and phonon calculations. These are not used in the manuscript.
 
## Archive
 
Figshare: https://doi.org/10.6084/m9.figshare.34057440
 
## Contact
 
Md. Mynul Hasan, hasanmynul2222.mh@gmail.com
 
