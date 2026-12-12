# StandY: TP53 Mutation & Gompertz Tumor Growth Simulator

**StandY** is an open-source, bilingual (Azerbaijani / English) computational oncology and bioinformatics platform built with Python and Streamlit. It integrates curated clinical variant data from **NIH ClinVar**, somatic hotspot statistics from **NCI *The TP53 Database***, real X-ray crystal coordinates from **RCSB PDB (`1TUP`)**, Gompertz tumor volume modeling, and sequence analysis algorithms.

## Key Features
1. **Gompertz Tumor Volume & *In Silico* Therapy Simulator:**
   - Models tumor volume progression ($\text{mm}^3$) using the Gompertz differential growth equation: $V(t) = V_0 \cdot \exp\left(\frac{a}{b}(1 - e^{-bt})\right)$ with healthy tissue baseline $a = 0$.
   - Incorporates biologically selective *in silico* targeted therapy constraints (e.g., **Rezatapopt** strictly for `Y220C`, **Nutlin-3a** for `TP53-WT` context, and **APR-246** for pathogenic missense variants).
2. **Real 3D Crystal Structure Viewer (`RCSB PDB: 1TUP`):**
   - Fetches and parses real experimental $\text{C}\alpha$ protein backbone and DNA phosphate ($\text{P}$) coordinates directly from `1TUP.pdb` to highlight mutated residues in 3D space.
3. **Codon-by-Codon Coding DNA & FASTA Scanner ($O(n)$):**
   - Automatically strips FASTA headers (`>`) and aligns full-length coding DNA (`1182 bp`, 393 codons) against reference `WILD_TYPE_DNA` in $O(n)$ linear time to classify missense, nonsense, and synonymous variants.
4. **NCI *The TP53 Database* Somatic Cohort Statistics:**
   - Displays published somatic tumor counts from the US National Cancer Institute (*The TP53 Database*, Release R20/R21).
5. **Computer Science Engine (Shuffled 5-Fold CV ML & DP Alignment):**
   - **Random Forest Regressor:** Evaluated via shuffled 5-fold cross-validation (`KFold`, `cross_val_predict`) with zero risk ($a = 0$) assigned to synonymous/silent variants.
   - **Levenshtein Dynamic Programming ($O(m \cdot n)$):** Identifies local windows on `WILD_TYPE_DNA` and translates nucleotide mismatches directly via the genetic code table.

## Scientific Acknowledgments & Disclaimer
Refined based on methodological feedback from **Dr. Kelvin Cesar De Andrade** (*The TP53 Database*, US National Cancer Institute — NIH/NCI) and **Suleiman Hajizadeh** (Institute of Molecular Biology and Biotechnologies, ANAS). This platform is intended strictly for educational and research simulation purposes and is not a clinical diagnostic tool.
