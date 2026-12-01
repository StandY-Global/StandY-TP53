# 🧬 StandY: Predictive Computational Oncology & TP53 Simulation Platform

**StandY** is an interactive bioinformatics and computational modeling platform developed for the *Sabahın Alimləri* (Regeneron ISEF-affiliated) Science Fair in the **Computer Science** category.

## 🚀 Key Algorithmic & Scientific Modules

1. **ClinVar Variant & Gompertz Differential Modeling:**
   - Models tumor progression across 30 curated NIH ClinVar *TP53* variants using the Gompertz differential growth equation:
     $$V(t) = V_0 \cdot \exp\left(\frac{a}{b}\left(1 - e^{-b \cdot t}\right)\right)$$
   - Integrates *in silico* targeted therapy simulation ($k_{drug}$ inhibition parameter, including *Rezatapopt* for `Y220C`).

2. **Bimodal DNA Sequence Scanner ($O(n)$ vs. $O(m \cdot n)$):**
   - **Exact Hotspot Matching:** Vectorized substring search operating in **$O(n)$** linear time complexity.
   - **Noisy/Shifted Alignment:** Dynamic Programming (Levenshtein edit-distance matrix) operating in **$O(m \cdot n)$** time and space complexity with real-time millisecond (`ms`) benchmarking.

3. **Machine Learning Pathogenicity Predictor (`Random Forest Regressor`):**
   - Trained on structural and domain features (residue position, DNA-binding core status, nonsense truncation) to predict oncogenic growth coefficients ($a$) for novel/unseen *TP53* variants.

4. **3D Structural Residue Mapping (`PDB: 1TUP`):**
   - Interactive 3D visualization of the human p53 core domain bound to target DNA, highlighting mutated amino acid coordinates.

5. **Clinical Cross-Validation (`TCGA / cBioPortal`):**
   - Validates simulated 12-month progression trajectories against observed clinical cohort metrics ($R^2 = 0.9937$).

## 🛠️ Tech Stack
- **Language:** Python 3
- **Frontend / Deployment:** Streamlit Cloud
- **Scientific & ML Libraries:** `NumPy`, `Pandas`, `Scikit-Learn`, `Plotly`

## 👨‍💻 Author
**Aliya Alisoy** — 10th Grade Student, Nakhchivan, Azerbaijan.
