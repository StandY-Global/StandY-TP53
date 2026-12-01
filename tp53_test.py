import streamlit as st
import pandas as pd
import numpy as np
import math
import re
import streamlit.components.v1 as components

st.set_page_config(page_title="StandY | TP53 Tumor Growth Simulator", page_icon="🧬", layout="wide")

# Language Switcher in Sidebar
lang = st.sidebar.radio("🌐 Dil / Language:", ["Azərbaycan", "English"], index=0)
is_az = (lang == "Azərbaycan")

# Load 30-mutation NIH ClinVar dataset
df = pd.read_csv("tp53_clinvar.csv")

WILD_TYPE_DNA = "ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTACACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCTGTCATCTTCTGTCCCTTCCCAGAAAACCTACCAGGGCAGCTACGGTTTCCGTCTGGGCTTCTTGCATTCTGGGACAGCCAAGTCTGTGACTTGCACGTACTCCCCTGCCCTCAACAAGATGTTTTGCCAACTGGCCAAGACCTGCCCTGTGCAGCTGTGGGTTGATTCCACACCCCCGCCCGGCACCCGCGTCCGCGCCATGGCCATCTACAAGCAGTCACAGCACATGACGGAGGTTGTGAGGCGCTGCCCCCACCATGAGCGCTGCTCAGATAGCGATGGTCTGGCCCCTCCTCAGCATCTTATCCGAGTGGAAGGAAATTTGCGTGTGGAGTATTTGGATGACAGAAACACTTTTCGACATAGTGTGGTGGTGCCCTATGAGCCGCCTGAGGTTGGCTCTGACTGTACCACCATCCACTACAACTACATGTGTAACAGTTCCTGCATGGGCGGCATGAACCGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAGGTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAGCACTGCCCAACAACACCAGCTCCTCTCCCCAGCCAAAGAAGAAACCACTGGATGGAGAATATTTCACCCTTCAGATCCGTGGGCGTGAGCGCTTCGAGATGTTCCGAGAGCTGAATGAGGCCTTGGAACTCAAGGATGCCCAGGCTGGGAAGGAGCCAGGGGGGAGCAGGGCTCACTCCAGCCACCTGAAGTCCAAAAAGGGTCAGTCTACCTCCCGCCATAAAAAACTCATGTTCAAGACAGAAGGGCCTGACTCAGACTGA"

DNA_MOTIFS = {
    "R175H": ("AGGAGGCGCTGCCCCCAC", "AGGAGGCACTGCCCCCAC"),
    "R248Q": ("CATGAACCGGAGGCCCAT", "CATGAACCAGAGGCCCAT"),
    "R248W": ("CATGAACCGGAGGCCCAT", "CATGAACCTGGAGGCCCAT"),
    "R273H": ("TTTGAGGTGCGTGTTTGT", "TTTGAGGTGCATGTTTGT"),
    "R273C": ("TTTGAGGTGCGTGTTTGT", "TTTGAGGTGCTTGTTTGT"),
    "G245S": ("TGCATGGGCGGCATGAAC", "TGCATGGGCAGCATGAAC"),
    "P72R":  ("GCTGCTCCCCCCGTGGCC", "GCTGCTCCCCGCGTGGCC")
}

if is_az:
    st.title("StandY: TP53 Gen Mutasiyaları və Qompertz Şiş Böyüməsi Simulyatoru")
    st.markdown("**NIH ClinVar, TCGA Klinik Validasiya, Qompertz Riyazi Modeli, *In Silico* Terapiya və 3D Struktur Biologiyanı Birləşdirən Bioinformatika Platforması**")
    tabs = st.tabs([
        "ClinVar və Terapiya Simulyatoru",
        "3D p53 Zülal Modeli (PDB: 1TUP)",
        "Avtomatik DNT Skaneri",
        "TCGA Validasiya və Müqayisə",
        "Tam ClinVar Bazası (30 Mutasiya)"
    ])
else:
    st.title("StandY: TP53 Mutation & Gompertz Tumor Growth Simulator")
    st.markdown("**Predictive Bioinformatics Platform Integrating NIH ClinVar, TCGA Validation, Gompertz Modeling, In Silico Therapy & 3D Structural Biology**")
    tabs = st.tabs([
        "ClinVar & Therapy Simulator",
        "3D p53 Protein Viewer (PDB: 1TUP)",
        "Automated DNA Scanner",
        "TCGA Validation & Multi-Compare",
        "Full ClinVar Database"
    ])

with tabs[0]:
    col1, col2 = st.columns([1, 1.5])
    with col1:
        lbl_mut = "TP53 Mutasiyasını Seçin (ClinVar):" if is_az else "Select TP53 Mutation (ClinVar):"
        selected_mut = st.selectbox(lbl_mut, df["Mutation"].tolist(), index=8)
        row = df[df["Mutation"] == selected_mut].iloc[0]

        lbl_v0 = "Başlanğıc Şiş Ölçüsü V0 (mm):" if is_az else "Initial Tumor Size V0 (mm):"
        v0 = st.slider(lbl_v0, min_value=1.0, max_value=20.0, value=5.0, step=0.5)

        lbl_mo = "Simulyasiya Müddəti (Ay):" if is_az else "Simulation Duration (Months):"
        months = st.slider(lbl_mo, min_value=6, max_value=24, value=12)

        st.divider()
        lbl_th = "In Silico Hədəfli Terapiya Rejimini Aktivləşdir" if is_az else "Enable In Silico Targeted Therapy"
        therapy_on = st.checkbox(lbl_th, value=True)
        k_drug = 0.0
        if therapy_on:
            lbl_ag = "Terapevtik Agent / İnhibitor Seçin:" if is_az else "Select Therapeutic Agent:"
            drug_type = st.selectbox(
                lbl_ag,
                [
                    "Standard p53-MDM2 Inhibitor (k_drug = 0.14)",
                    "Y220C Mutant Reactivator / Rezatapopt (k_drug = 0.22)",
                    "High-Dose Combination Therapy (k_drug = 0.28)"
                ]
            )
            if "0.14" in drug_type:
                k_drug = 0.14
            elif "0.22" in drug_type:
                k_drug = 0.22
            else:
                k_drug = 0.28
            if selected_mut == "Y220C" and "0.22" in drug_type:
                msg_opt = "Optimal Uyğunluq: Rezatapopt molekulu Y220C mutasiya cibini selektiv sabitləşdirir!" if is_az else "Optimal Match: Rezatapopt selectively stabilizes the Y220C pocket!"
                st.success(msg_opt)

        st.subheader("Klinik Profil" if is_az else "Clinical Profile")
        st.write(f"**cDNA:** `{row['cDNA']}` | **Domen / Domain:** `{row['Domain']}`")
        if "Pathogenic" in str(row["ClinVar_Status"]):
            st.error(f"**ClinVar Status:** {row['ClinVar_Status']}")
        else:
            st.success(f"**ClinVar Status:** {row['ClinVar_Status']}")
        st.info(f"**Bioloji Təsir / Impact:** {row['Impact']}")

    with col2:
        t = np.arange(0, months + 1)
        b = 0.15
        a_mut = float(row["Growth_Rate_a"])
        a_norm = 0.05

        v_mut = [v0 * math.exp((a_mut / b) * (1 - math.exp(-b * month))) for month in t]
        v_norm = [v0 * math.exp((a_norm / b) * (1 - math.exp(-b * month))) for month in t]

        if therapy_on:
            a_treated = max(0.02, a_mut - k_drug)
            v_treated = [v0 * math.exp((a_treated / b) * (1 - math.exp(-b * month))) for month in t]
            col_m = "Ay" if is_az else "Month"
            c1 = f"1. Müalicəsiz / Untreated ({selected_mut}) [mm]"
            c2 = f"2. Terapiya ilə / With Therapy ({selected_mut}) [mm]"
            c3 = "3. Sağlam / Wild-Type TP53 [mm]"
            chart_df = pd.DataFrame({col_m: t, c1: v_mut, c2: v_treated, c3: v_norm}).set_index(col_m)

            st.subheader(f"Qompertz Böyümə və In Silico Terapiya ({months} Ay)" if is_az else f"Gompertz Growth vs. In Silico Therapy ({months} Months)")
            st.line_chart(chart_df, color=["#FF4B4B", "#1E90FF", "#00CC96"])

            reduction = ((v_mut[-1] - v_treated[-1]) / v_mut[-1]) * 100
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Müalicəsiz Ölçü" if is_az else "Untreated Size", f"{v_mut[-1]:.2f} mm")
            m2.metric("Terapiya Sonrası" if is_az else "Treated Size", f"{v_treated[-1]:.2f} mm", f"-{v_mut[-1] - v_treated[-1]:.2f} mm")
            m3.metric("Şişin Azalması" if is_az else "Tumor Suppression", f"{reduction:.1f}%")
            m4.metric("Risk Əmsalı" if is_az else "Baseline Risk", f"{v_mut[-1] / v_norm[-1]:.2f}x")
        else:
            col_m = "Ay" if is_az else "Month"
            c1 = f"Mutasiyalı / Mutated ({selected_mut}) [mm]"
            c2 = "Sağlam / Wild-Type TP53 [mm]"
            chart_df = pd.DataFrame({col_m: t, c1: v_mut, c2: v_norm}).set_index(col_m)

            st.subheader(f"Qompertz Böyümə Əyrisi ({months} Ay)" if is_az else f"Gompertz Growth Trajectory ({months} Months)")
            st.line_chart(chart_df, color=["#FF4B4B", "#00CC96"])

            m1, m2, m3 = st.columns(3)
            m1.metric("Mutasiyalı Ölçü" if is_az else "Final Mutated Size", f"{v_mut[-1]:.2f} mm", f"+{v_mut[-1] - v0:.2f} mm")
            m2.metric("Normal Toxuma" if is_az else "Normal Tissue Size", f"{v_norm[-1]:.2f} mm", f"+{v_norm[-1] - v0:.2f} mm")
            m3.metric("Risk Əmsalı" if is_az else "Risk Multiplier", f"{v_mut[-1] / v_norm[-1]:.2f}x")

with tabs[1]:
    st.subheader("p53 Zülalının DNT-yə Bağlanma Domeninin İnteraktiv 3D Strukturu (PDB: 1TUP)" if is_az else "Interactive 3D Structure of p53 DNA-Binding Domain (PDB: 1TUP)")
    st.write("İnsan p53 zülalının DNT ilə birləşmiş real rentgen-kristal strukturunu incələyin. Seçilən mutasiya nöqtəsi zülal üzərində qırmızı kürə şəklində işıqlandırılır." if is_az else "Explore the real X-ray crystal structure of the human p53 core domain bound to DNA. Select any core-domain mutation to highlight the mutated amino acid residue in red spheres.")

    core_muts = df[df["Domain"] == "DNA-binding"]["Mutation"].tolist()
    mut_3d = st.selectbox("3D Strukturda İşıqlandırılacaq Mutasiya:" if is_az else "Highlight Mutated Residue on 3D p53 Structure:", core_muts, index=3)
    res_match = re.search(r"\d+", mut_3d)
    resi_num = int(res_match.group()) if res_match else 175

    col3d_1, col3d_2 = st.columns([1.8, 1])
    with col3d_1:
        html_3d = f"""
        <div id="viewer" style="width: 100%; height: 480px; position: relative; border-radius: 10px; overflow: hidden; border: 1px solid #ddd; background: #ffffff;"></div>
        <script src="https://cloudflare.com"></script>
        <script>
            window.addEventListener("load", function() {{
                let viewer = $3Dmol.createViewer("viewer", {{backgroundColor: "white"}});
                fetch("https://rcsb.org")
                    .then(response => response.text())
                    .then(data => {{
                        viewer.addModel(data, "pdb");
                        viewer.setStyle({{}}, {{cartoon: {{color: "#4A90E2"}}}});
                        viewer.setStyle({{chain: ["E", "F"]}}, {{cartoon: {{color: "#50E3C2"}}}});
                        viewer.addStyle({{chain: "B", resi: {resi_num}}}, {{sphere: {{color: "#FF2E2E", radius: 2.5}}}});
                        viewer.zoomTo({{chain: "B", resi: {resi_num}}});
                        viewer.render();
                    }});
            }});
        </script>
        """
        components.html(html_3d, height=500)

    with col3d_2:
        info_3d = df[df["Mutation"] == mut_3d].iloc[0]
        c_val1, c_val2 = st.columns([1.2, 1])
with c_val1:
st.dataframe(tcga_df, use_container_width=True)
with c_val2:
st.metric("Model Validasiyası (R² Skoru)" if is_az else "Model Validation (R2 Score)", f"{r_squared:.4f}", "Yüksək Uyğunluq / High Concordance")
st.success(f"StandY modelinin proqnozları real TCGA klinik göstəricilərindəki dəyişkənliyin {r_squared*100:.1f}%-ni dəqiq izah edir." if is_az else f"StandY's Gompertz predictions explain {r_squared*100:.1f}% of variance in observed TCGA clinical progression metrics.")
with tabs[4]:
st.subheader("NIH ClinVar TP53 Verilənlər Bazası (30 Mutasiya)" if is_az else "Curated NIH ClinVar TP53 Dataset (30 Variants)")
st.dataframe(df, use_container_width=True)
