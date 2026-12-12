import math
import re
import time
import urllib.request
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
import streamlit as st

st.set_page_config(
    page_title="StandY | TP53 Tumor Growth Simulator",
    page_icon="🧬",
    layout="wide",
)

lang = st.sidebar.radio(
    "🌐 Dil / Language:", ["Azərbaycan", "English"], index=0
)
is_az = lang == "Azərbaycan"

df = pd.read_csv("tp53_clinvar.csv")

WILD_TYPE_DNA = (
    "ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTACACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCTGTCATCTTCTGTCCCTTCCCAGAAAACCTACCAGGGCAGCTACGGTTTCCGTCTGGGCTTCTTGCATTCTGGGACAGCCAAGTCTGTGACTTGCACGTACTCCCCTGCCCTCAACAAGATGTTTTGCCAACTGGCCAAGACCTGCCCTGTGCAGCTGTGGGTTGATTCCACACCCCCGCCCGGCACCCGCGTCCGCGCCATGGCCATCTACAAGCAGTCACAGCACATGACGGAGGTTGTGAGGCGCTGCCCCCACCATGAGCGCTGCTCAGATAGCGATGGTCTGGCCCCTCCTCAGCATCTTATCCGAGTGGAAGGAAATTTGCGTGTGGAGTATTTGGATGACAGAAACACTTTTCGACATAGTGTGGTGGTGCCCTATGAGCCGCCTGAGGTTGGCTCTGACTGTACCACCATCCACTACAACTACATGTGTAACAGTTCCTGCATGGGCGGCATGAACCGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAGGTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAGCACTGCCCAACAACACCAGCTCCTCTCCCCAGCCAAAGAAGAAACCACTGGATGGAGAATATTTCACCCTTCAGATCCGTGGGCGTGAGCGCTTCGAGATGTTCCGAGAGCTGAATGAGGCCTTGGAACTCAAGGATGCCCAGGCTGGGAAGGAGCCAGGGGGGAGCAGGGCTCACTCCAGCCACCTGAAGTCCAAAAAGGGTCAGTCTACCTCCCGCCATAAAAAACTCATGTTCAAGACAGAAGGGCCTGACTCAGACTGA"
)

CODON_TABLE = {
    "TTT": "F",
    "TTC": "F",
    "TTA": "L",
    "TTG": "L",
    "TCT": "S",
    "TCC": "S",
    "TCA": "S",
    "TCG": "S",
    "TAT": "Y",
    "TAC": "Y",
    "TAA": "*",
    "TAG": "*",
    "TGT": "C",
    "TGC": "C",
    "TGA": "*",
    "TGG": "W",
    "CTT": "L",
    "CTC": "L",
    "CTA": "L",
    "CTG": "L",
    "CCT": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "CAT": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "CGT": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "ATT": "I",
    "ATC": "I",
    "ATA": "I",
    "ATG": "M",
    "ACT": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "AAT": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "AGT": "S",
    "AGC": "S",
    "AGA": "R",
    "AGG": "R",
    "GTT": "V",
    "GTC": "V",
    "GTA": "V",
    "GTG": "V",
    "GCT": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "GAT": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "GGT": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}

SILENT_VARIANTS = {"R213R", "P36P"}


def is_silent_or_benign(mut_name, status_str):
  return (
      mut_name in SILENT_VARIANTS
      or "Wild-Type" in mut_name
      or "Benign" in status_str
      or "Synonymous" in status_str
  )


if is_az:
  st.title("StandY: TP53 Gen Mutasiyaları və Qompertz Şiş Böyüməsi Simulyatoru")
  st.markdown(
      "**NIH ClinVar, NCI TP53 Bazası, Qompertz Həcm Modeli, *In Silico*"
      " Terapiya və Real 3D Struktur Biologiyanı (PDB: 1TUP) Birləşdirən"
      " Platforma**"
  )
  tabs = st.tabs([
      "ClinVar və Terapiya Simulyatoru",
      "3D p53 Zülal Modeli (PDB: 1TUP)",
      "Kodon-Kodon DNT Skaneri",
      "Çoxlu Müqayisə və NCI Kohort Statistikası",
      "Tam ClinVar Bazası (30 Variant)",
      "CS: ML (CV) və DP Alqoritmləri",
  ])
else:
  st.title("StandY: TP53 Mutation & Gompertz Tumor Growth Simulator")
  st.markdown(
      "**Bioinformatics Platform Integrating NIH ClinVar, NCI TP53 Database,"
      " Gompertz Volume Modeling, In Silico Therapy & Real 3D Structure (PDB:"
      " 1TUP)**"
  )
  tabs = st.tabs([
      "ClinVar & Therapy Simulator",
      "3D p53 Protein Viewer (PDB: 1TUP)",
      "Codon-Level DNA Scanner",
      "Multi-Compare & NCI Cohort Stats",
      "Full ClinVar Database (30 Variants)",
      "CS: ML (CV) & DP Alignment",
  ])

# TAB 0: GOMPERTZ & THERAPY
with tabs[0]:
  col1, col2 = st.columns([1, 1.5])
  with col1:
    lbl_mut = (
        "TP53 Variantını Seçin (ClinVar):"
        if is_az
        else "Select TP53 Variant (ClinVar):"
    )
    selected_mut = st.selectbox(lbl_mut, df["Mutation"].tolist(), index=8)
    row = df[df["Mutation"] == selected_mut].iloc[0]
    status_str = str(row["ClinVar_Status"])
    silent_or_wt = is_silent_or_benign(selected_mut, status_str)

    lbl_v0 = (
        "Başlanğıc Şiş Həcmi V0 (mm³):"
        if is_az
        else "Initial Tumor Volume V0 (mm³):"
    )
    v0 = st.slider(lbl_v0, min_value=10.0, max_value=200.0, value=50.0, step=5.0)

    lbl_mo = (
        "Simulyasiya Müddəti (Ay):"
        if is_az
        else "Simulation Duration (Months):"
    )
    months = st.slider(lbl_mo, min_value=6, max_value=24, value=12)

    st.divider()
    lbl_th = (
        "In Silico Hədəfli Terapiya Rejimini Aktivləşdir"
        if is_az
        else "Enable In Silico Targeted Therapy"
    )
    therapy_on = st.checkbox(lbl_th, value=True)
    k_drug = 0.0
    drug_valid = False
    drug_type = "None"

    if therapy_on:
      lbl_ag = (
          "Terapevtik Agent Seçin:" if is_az else "Select Therapeutic Agent:"
      )
      drug_type = st.selectbox(
          lbl_ag,
          [
              "Y220C Selective Reactivator — Rezatapopt (k_drug = 0.22)",
              (
                  "MDM2-p53 Inhibitor (TP53-WT Tumor Context) — Nutlin-3a"
                  " (k_drug = 0.14)"
              ),
              "Experimental Missense Refolding Agent — APR-246 (k_drug = 0.16)",
          ],
      )
      if "Rezatapopt" in drug_type:
        if selected_mut == "Y220C":
          k_drug = 0.22
          drug_valid = True
          st.success(
              "Bioloji Uyğunluq: Rezatapopt Y220C mutasiya cibini selektiv"
              " sabitləşdirir!"
              if is_az
              else (
                  "Biological Match: Rezatapopt selectively stabilizes the"
                  " Y220C structural pocket!"
              )
          )
        else:
          st.warning(
              f"Bioloji Məhdudiyyət: Rezatapopt yalnız Y220C mutasiyası üçün"
              f" selektivdir ({selected_mut} üzərində effektiv deyil)."
              if is_az
              else (
                  "Biological Constraint: Rezatapopt is strictly selective for"
                  f" Y220C (inactive on {selected_mut})."
              )
          )
      elif "MDM2" in drug_type:
        if "Wild-Type" in selected_mut:
          st.info(
              "Bioloji Qeyd: MDM2 inhibitorları (Nutlin-3a) sağlam toxumaya"
              " yox, TP53-WT (mutasiyasız TP53 daşıyan) şiş hüceyrələrinə"
              " təsir edir; normal bazada əlavə böyümə olmadığı üçün (a = 0)"
              " həcm sabit qalır."
              if is_az
              else (
                  "Biological Note: MDM2 inhibitors target TP53-WT tumor cells"
                  " rather than normal tissue; since baseline normal growth is"
                  " a = 0, volume remains constant."
              )
          )
        else:
          st.warning(
              f"Bioloji Məhdudiyyət: MDM2 inhibitorları mutant TP53"
              f" ({selected_mut}) daşıyan şişlərdə təsir göstərmir."
              if is_az
              else (
                  "Biological Constraint: MDM2 inhibitors are ineffective in"
                  f" TP53-mutant ({selected_mut}) tumors."
              )
          )
      else:
        if "*" in selected_mut or silent_or_wt:
          st.warning(
              "Bioloji Məhdudiyyət: APR-246 yalnız patogen missense"
              " mutasiyalara tətbiq olunur (kəsilmiş *, səssiz və ya normal"
              " variantlara aid deyil)."
              if is_az
              else (
                  "Biological Constraint: APR-246 applies only to pathogenic"
                  " missense variants (not nonsense *, silent, or Wild-Type)."
              )
          )
        else:
          k_drug = 0.16
          drug_valid = True
          st.info(
              "Missense mutant p53 konformasiyasının qismən bərpası simulyasiya"
              " edilir."
              if is_az
              else (
                  "Simulating partial conformational refolding of missense"
                  " mutant p53."
              )
          )

    st.subheader("Klinik Profil" if is_az else "Clinical Profile")
    st.write(
        f"**cDNA:** `{row['cDNA']}` | **Domen / Domain:** `{row['Domain']}`"
    )
    if "Pathogenic" in status_str and not silent_or_wt:
      st.error(f"**ClinVar Status:** {status_str}")
    elif silent_or_wt:
      st.success(f"**ClinVar Status:** {status_str}")
    else:
      st.warning(f"**ClinVar Status:** {status_str}")
    st.info(f"**Bioloji Təsir / Impact:** {row['Impact']}")

  with col2:
    t = np.arange(0, months + 1)
    b = 0.15
    a_mut = 0.0 if silent_or_wt else float(row["Growth_Rate_a"])
    v_mut = [
        v0 * math.exp((a_mut / b) * (1 - math.exp(-b * month))) for month in t
    ]
    v_norm = [v0 for _ in t]

    if therapy_on and drug_valid and k_drug > 0 and a_mut > 0:
      a_treated = max(0.0, a_mut - k_drug)
      v_treated = [
          v0 * math.exp((a_treated / b) * (1 - math.exp(-b * month)))
          for month in t
      ]
      col_m = "Ay" if is_az else "Month"
      c1 = f"1. Müalicəsiz / Untreated ({selected_mut}) [mm³]"
      c2 = f"2. Terapiya ilə / With Therapy ({selected_mut}) [mm³]"
      c3 = "3. Sağlam Toxuma / Healthy Tissue (a=0) [mm³]"
      chart_df = pd.DataFrame(
          {col_m: t, c1: v_mut, c2: v_treated, c3: v_norm}
      ).set_index(col_m)

      st.subheader(
          f"Qompertz Həcm Böyüməsi və Terapiya ({months} Ay)"
          if is_az
          else f"Gompertz Volume Growth vs. Therapy ({months} Months)"
      )
      st.line_chart(chart_df, color=["#FF4B4B", "#1E90FF", "#00CC96"])

      reduction = ((v_mut[-1] - v_treated[-1]) / v_mut[-1]) * 100
      m1, m2, m3, m4 = st.columns(4)
      m1.metric(
          "Müalicəsiz Həcm" if is_az else "Untreated Volume",
          f"{v_mut[-1]:.1f} mm³",
      )
      m2.metric(
          "Terapiya Sonrası" if is_az else "Treated Volume",
          f"{v_treated[-1]:.1f} mm³",
          f"-{v_mut[-1] - v_treated[-1]:.1f} mm³",
      )
      m3.metric(
          "Şişin Ləngidilməsi" if is_az else "Volume Suppression",
          f"{reduction:.1f}%",
      )
      m4.metric(
          "Həcm Artım Nisbəti" if is_az else "Volume Fold-Change",
          f"{v_mut[-1] / v0:.2f}x",
      )
    else:
      col_m = "Ay" if is_az else "Month"
      c1 = f"Seçilmiş Variant ({selected_mut}) [mm³]"
      c2 = "Sağlam Toxuma / Healthy Tissue (a=0) [mm³]"
      chart_df = pd.DataFrame({col_m: t, c1: v_mut, c2: v_norm}).set_index(col_m)

      st.subheader(
          f"Qompertz Şiş Həcmi Əyrisi ({months} Ay)"
          if is_az
          else f"Gompertz Tumor Volume Trajectory ({months} Months)"
      )
      st.line_chart(chart_df, color=["#FF4B4B", "#00CC96"])

      m1, m2, m3 = st.columns(3)
      m1.metric(
          "Son Həcm" if is_az else "Final Volume",
          f"{v_mut[-1]:.1f} mm³",
          f"+{v_mut[-1] - v0:.1f} mm³",
      )
      m2.metric(
          "Sağlam Toxuma (a=0)" if is_az else "Healthy Tissue (a=0)",
          f"{v_norm[-1]:.1f} mm³",
          "0.0 mm³",
      )
      m3.metric(
          "Həcm Artım Nisbəti" if is_az else "Volume Fold-Change",
          f"{v_mut[-1] / v0:.2f}x",
      )

    report_txt = (
        "==========================================================\nSTANDY"
        " COMPUTATIONAL ONCOLOGY SIMULATION"
        f" REPORT\n==========================================================\nAuthor:"
        f" Aliya Alisoy (Nakhchivan, Azerbaijan)\nSelected Variant:"
        f" {selected_mut} ({row['cDNA']})\nProtein Domain:"
        f" {row['Domain']}\nClinVar Status: {status_str}\nInitial Tumor Volume"
        f" (V0): {v0:.1f} mm3\nDuration: {months} Months\nFinal Volume:"
        f" {v_mut[-1]:.1f} mm3\nHealthy Tissue Baseline (a=0):"
        f" {v_norm[-1]:.1f} mm3\nVolume Fold-Change:"
        f" {v_mut[-1] / v0:.2f}x\n==========================================================\n"
    )
    st.download_button(
        label="📄 Simulyasiya Hesabatını Yüklə (.TXT)"
        if is_az
        else "📄 Download Simulation Report (.TXT)",
        data=report_txt.encode("utf-8"),
        file_name=f"StandY_{selected_mut}_{months}Mo_Report.txt",
        mime="text/plain",
    )

# TAB 1: REAL 3D PDB VIEWER (1TUP)
with tabs[1]:
  st.subheader(
      "p53 Zülalının Real Rentgen-Kristal Strukturu (RCSB PDB: 1TUP)"
      if is_az
      else "Real X-Ray Crystal Structure of p53-DNA Complex (RCSB PDB: 1TUP)"
  )
  st.write(
      "Birbaşa RCSB Protein Data Bank (1TUP.pdb) faylından yüklənmiş real"
      " rentgen-kristal atom koordinatları. Seçilən mutasiya nöqtəsi qırmızı"
      " kürə ilə işıqlandırılır."
      if is_az
      else (
          "Real X-ray crystal coordinates parsed directly from RCSB Protein"
          " Data Bank (1TUP.pdb). Selected residue is highlighted in red."
      )
  )

  core_muts = df[df["Domain"] == "DNA-binding"]["Mutation"].tolist()
  mut_3d = st.selectbox(
      "3D Strukturda İşıqlandırılacaq Mutasiya:"
      if is_az
      else "Highlight Mutated Residue on 3D PDB Structure:",
      core_muts,
      index=3,
  )
  res_match = re.search(r"\d+", mut_3d)
  resi_num = int(res_match.group()) if res_match else 175

  @st.cache_data
  def load_real_1tup_coords():
    pdb_url = "https://files." + "rcsb.org/download/1TUP.pdb"
    req = urllib.request.Request(pdb_url, headers={"User-Agent": "Mozilla/5.0"})
    pdb_text = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
    p53_ca, dna_p, res_map = [], [], {}
    for line in pdb_text.splitlines():
      if line.startswith("ATOM  "):
        atom = line[12:16].strip()
        chain = line[21]
        res_seq = int(line[22:26].strip())
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        if chain == "B" and atom == "CA":
          p53_ca.append((x, y, z, res_seq))
          res_map[res_seq] = (x, y, z)
        elif chain in ("E", "F") and atom == "P":
          dna_p.append((x, y, z, chain))
    return p53_ca, dna_p, res_map

  col3d_1, col3d_2 = st.columns([1.8, 1])
  with col3d_1:
    try:
      p53_ca, dna_p, res_map = load_real_1tup_coords()
      fig_3d = go.Figure()
      fig_3d.add_trace(
          go.Scatter3d(
              x=[p[0] for p in p53_ca],
              y=[p[1] for p in p53_ca],
              z=[p[2] for p in p53_ca],
              mode="lines+markers",
              name="p53 Core Domain (1TUP Chain B)",
              line=dict(color="#2E86DE", width=5),
              marker=dict(size=2, color="#2E86DE"),
          )
      )
      for ch, col in [("E", "#10AC84"), ("F", "#1DD1A1")]:
        pts = [p for p in dna_p if p[3] == ch]
        fig_3d.add_trace(
            go.Scatter3d(
                x=[p[0] for p in pts],
                y=[p[1] for p in pts],
                z=[p[2] for p in pts],
                mode="lines",
                name=f"DNA Strand {ch} (1TUP)",
                line=dict(color=col, width=5),
            )
        )
      if resi_num in res_map:
        mx, my, mz = res_map[resi_num]
        fig_3d.add_trace(
            go.Scatter3d(
                x=[mx],
                y=[my],
                z=[mz],
                mode="markers+text",
                name=f"Mutated: {mut_3d}",
                text=[f"{mut_3d} (Pos {resi_num})"],
                textposition="top center",
                marker=dict(size=12, color="#EE5253"),
            )
        )
      fig_3d.update_layout(
          height=480,
          margin=dict(l=0, r=0, b=0, t=10),
          scene=dict(
              xaxis_title="X (Å)", yaxis_title="Y (Å)", zaxis_title="Z (Å)"
          ),
      )
      st.plotly_chart(fig_3d, use_container_width=True)
    except Exception as e:
      st.error(f"RCSB PDB yükləmə xətası: {e}")

  with col3d_2:
    info_3d = df[df["Mutation"] == mut_3d].iloc[0]
    st.markdown(f"### Amin Turşusu Mövqeyi / Residue: `{resi_num}`")
    st.write(f"**Variant:** `{mut_3d}` (`{info_3d['cDNA']}`)")
    st.write("**Mənbə / Source:** `RCSB PDB: 1TUP (Real Cα & DNA P atoms)`")
    if "Pathogenic" in str(info_3d["ClinVar_Status"]):
      st.error(f"**Status:** {info_3d['ClinVar_Status']}")
    else:
      st.warning(f"**Status:** {info_3d['ClinVar_Status']}")
    st.info(f"**Struktur Təsiri / Impact:** {info_3d['Impact']}")

# TAB 2: REAL CODON-BY-CODON DNA SCANNER (WITH FASTA HEADER CLEANER)
with tabs[2]:
  st.subheader(
      "Kodon-Kodon TP53 DNT Ardıcıllığı Mutasiya Skaneri (O(n))"
      if is_az
      else "Codon-Level TP53 DNA Sequence Mutation Scanner (O(n))"
  )
  st.write(
      "Daxil edilən DNT (və ya FASTA) ardıcıllığı referans WILD_TYPE_DNA (1182"
      " bp, 393 kodon) ilə kodon-kodon müqayisə edilərək bütün nöqtə"
      " mutasiyaları tapılır."
      if is_az
      else (
          "Compares input coding DNA/FASTA directly against reference"
          " WILD_TYPE_DNA (1182 bp, 393 codons) in O(n) linear time."
      )
  )

  sample_choice = st.radio(
      "Test Üçün Nümunə Seçin:" if is_az else "Load Sample Coding Sequence:",
      [
          "Sample 1: R175H Hotspot (c.524G>A)",
          "Sample 2: R248Q Hotspot (c.743G>A)",
          "Sample 3: Wild-Type Normal TP53",
          "Custom Input",
      ],
      horizontal=True,
  )

  wt_list = list(WILD_TYPE_DNA)
  if "R175H" in sample_choice:
    wt_list[523] = "A"
    default_seq = "".join(wt_list)
  elif "R248Q" in sample_choice:
    wt_list[742] = "A"
    default_seq = "".join(wt_list)
  elif "Wild-Type" in sample_choice:
    default_seq = WILD_TYPE_DNA
  else:
    default_seq = ""

  raw_input = st.text_area(
      "Kodlaşdırıcı DNT / FASTA Ardıcıllığı (5' -> 3'):"
      if is_az
      else "Enter Coding DNA / FASTA Sequence (5' -> 3'):",
      value=default_seq,
      height=140,
  )
  cleaned_lines = [
      line.strip()
      for line in raw_input.splitlines()
      if not line.strip().startswith(">")
  ]
  user_dna = "".join(cleaned_lines).upper().replace(" ", "")

  if st.button("Kodon Skanını Başlat" if is_az else "Run Codon Scan"):
    if len(user_dna) != len(WILD_TYPE_DNA):
      st.warning(
          f"Tam kodlaşdırıcı ardıcıllıq 1182 nukleotid olmalıdır (daxil edilən:"
          f" {len(user_dna)} bp). Qısa fraqmentlər üçün 6-cı bölmədəki DP"
          " modulundan istifadə edin."
          if is_az
          else (
              f"Full CDS alignment expects 1182 bp (entered: {len(user_dna)}"
              " bp). For short fragments, use the DP Alignment tab."
          )
      )
    else:
      found_mutations = []
      for codon_idx in range(len(WILD_TYPE_DNA) // 3):
        start = codon_idx * 3
        wt_codon = WILD_TYPE_DNA[start : start + 3]
        mut_codon = user_dna[start : start + 3]
        if wt_codon != mut_codon:
          wt_aa = CODON_TABLE.get(wt_codon, "?")
          mut_aa = CODON_TABLE.get(mut_codon, "?")
          pos = codon_idx + 1
          mut_code = f"{wt_aa}{pos}{mut_aa}"
          mut_type = (
              "Synonymous (Silent)"
              if wt_aa == mut_aa
              else ("Nonsense (Stop)" if mut_aa == "*" else "Missense")
          )
          found_mutations.append((pos, wt_codon, mut_codon, mut_code, mut_type))

      if not found_mutations:
        st.success(
            "Nəticə: DNT ardıcıllığı 100% normal Wild-Type TP53 genidir (0"
            " mutasiya)."
            if is_az
            else (
                "Result: Sequence matches 100% Wild-Type TP53 (0 mutations"
                " detected)."
            )
        )
      else:
        for pos, wt_c, mut_c, m_code, m_type in found_mutations:
          match_row = df[df["Mutation"] == m_code]
          if not match_row.empty:
            r = match_row.iloc[0]
            r_status = str(r["ClinVar_Status"])
            if is_silent_or_benign(m_code, r_status):
              st.success(
                  f"Xoşxassəli / Səssiz Variant: **TP53 {m_code}** (`{wt_c} ->"
                  f" {mut_c}`, {m_type}) | ClinVar: **{r_status}**"
              )
            elif "Conflicting" in r_status or "Uncertain" in r_status:
              st.warning(
                  f"Mübahisəli Variant: **TP53 {m_code}** (`{wt_c} -> {mut_c}`,"
                  f" {m_type}) | ClinVar: **{r_status}**"
              )
            else:
              st.error(
                  f"Patogen Mutasiya Tapıldı: **TP53 {m_code}** (`{wt_c} ->"
                  f" {mut_c}`, {m_type}) | ClinVar: **{r_status}**"
              )
            st.write(f"**Bioloji Təsir:** {r['Impact']}")
          else:
            if m_type == "Synonymous (Silent)":
              st.info(
                  f"Səssiz Dəyişiklik: **Kodon {pos}** (`{wt_c} -> {mut_c}` ->"
                  f" **{m_code}**, {m_type})"
              )
            else:
              st.warning(
                  f"Dəyişiklik Tapıldı: **Kodon {pos}** (`{wt_c} -> {mut_c}` ->"
                  f" **{m_code}**, Növ: **{m_type}**)"
              )

# TAB 3: MULTI-VARIANT COMPARE & REAL NCI TP53 COHORT STATS
with tabs[3]:
  st.subheader(
      "Çoxlu Mutasiya Müqayisəsi və NCI TP53 Bazası Kohort Statistikası"
      if is_az
      else "Multi-Variant Comparison & NCI TP53 Database Cohort Statistics"
  )

  selected_multi = st.multiselect(
      "Müqayisə Ediləcək TP53 Variantlarını Seçin:"
      if is_az
      else "Select TP53 Variants to Compare:",
      df["Mutation"].tolist(),
      default=["Wild-Type (Normal)", "Y220C", "R273H", "R175H"],
  )

  if selected_multi:
    t_comp = np.arange(0, 13)
    b_comp = 0.15
    v0_comp = 50.0
    col_m = "Ay" if is_az else "Month"
    comp_data = {col_m: t_comp}
    for mut in selected_multi:
      m_row = df[df["Mutation"] == mut].iloc[0]
      a_val = (
          0.0
          if is_silent_or_benign(mut, str(m_row["ClinVar_Status"]))
          else float(m_row["Growth_Rate_a"])
      )
      comp_data[mut] = [
          v0_comp * math.exp((a_val / b_comp) * (1 - math.exp(-b_comp * m)))
          for m in t_comp
      ]

    comp_df = pd.DataFrame(comp_data).set_index(col_m)
    st.line_chart(comp_df)

  st.divider()
  st.subheader(
      "NCI 'The TP53 Database' Üzrə Real Klinik Mutasiya Tezlikləri"
      if is_az
      else "Real Somatic Hotspot Frequencies from NCI 'The TP53 Database'"
  )
  nci_stats_df = pd.DataFrame({
      "Hotspot Variant": [
          "R175H",
          "R248Q",
          "R273H",
          "R248W",
          "R282W",
          "G245S",
          "R249S",
          "Y220C",
      ],
      "cDNA Change": [
          "c.524G>A",
          "c.743G>A",
          "c.818G>A",
          "c.742C>T",
          "c.844C>T",
          "c.733G>A",
          "c.747G>T",
          "c.659A>G",
      ],
      "NCI TP53 Database Somatic Tumor Count": [
          1398,
          1047,
          969,
          845,
          649,
          501,
          432,
          388,
      ],
      "Structural Class": [
          "Structural",
          "DNA-Contact",
          "DNA-Contact",
          "DNA-Contact",
          "Structural",
          "Structural",
          "Structural",
          "Pocket-Creating",
      ],
  })
  st.dataframe(nci_stats_df, use_container_width=True)
  st.caption(
      "Mənbə / Source: US National Cancer Institute (NCI) — The TP53 Database"
      " (Release R20/R21) | https://tp53." + "cancer.gov/"
  )

# TAB 4: FULL DATASET
with tabs[4]:
  st.subheader(
      "NIH ClinVar TP53 Verilənlər Bazası (30 Variant)"
      if is_az
      else "Curated NIH ClinVar TP53 Dataset (30 Variants)"
  )
  st.dataframe(df, use_container_width=True)

# TAB 5: CS ENGINE (SHUFFLED 5-FOLD CV & CODON-AWARE DP ALIGNMENT)
with tabs[5]:
  st.subheader(
      "Kompüter Elmləri Mühərriki: Maşın Öyrənməsi (CV) və Dinamik"
      " Proqramlaşdırma"
      if is_az
      else (
          "Computer Science Engine: Machine Learning (CV) & DP Sequence"
          " Alignment"
      )
  )
  cs_col1, cs_col2 = st.columns(2)

  with cs_col1:
    st.markdown("### 1. Random Forest Regressor (Shuffled 5-Fold CV)")

    @st.cache_resource
    def train_cached_rf(data_df):
      df_ml = data_df.copy()
      df_ml["Pos"] = df_ml["Mutation"].apply(
          lambda x: (
              int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 1
          )
      )
      df_ml["Is_DBD"] = (df_ml["Domain"] == "DNA-binding").astype(int)
      df_ml["Is_Stop"] = df_ml["Mutation"].str.contains(r"\*").astype(int)
      df_ml["Target_a"] = df_ml.apply(
          lambda r: (
              0.0
              if is_silent_or_benign(
                  str(r["Mutation"]), str(r["ClinVar_Status"])
              )
              else float(r["Growth_Rate_a"])
          ),
          axis=1,
      )
      X_mat = df_ml[["Pos", "Is_DBD", "Is_Stop"]]
      y_vec = df_ml["Target_a"]

      kf = KFold(n_splits=5, shuffle=True, random_state=42)
      base_rf = RandomForestRegressor(
          n_estimators=100, max_depth=4, random_state=42
      )
      oof_preds = cross_val_predict(base_rf, X_mat, y_vec, cv=kf)
      cv_r2 = r2_score(y_vec, oof_preds)
      cv_mae = mean_absolute_error(y_vec, oof_preds)

      final_rf = RandomForestRegressor(
          n_estimators=100, max_depth=4, random_state=42
      )
      final_rf.fit(X_mat, y_vec)
      return final_rf, cv_r2, cv_mae

    rf_model, cv_r2_val, cv_mae_val = train_cached_rf(df)

    in_pos = st.number_input(
        "Amino Acid Position (1 - 393):", min_value=1, max_value=393, value=245
    )
    in_dbd = st.selectbox(
        "Protein Domain:", ["DNA-binding Core (94-312)", "Other Domain"]
    )
    in_type = st.selectbox(
        "Mutation Effect:",
        [
            "Missense (Amino Acid Substitution)",
            "Nonsense (Premature Stop Codon *)",
            "Synonymous / Silent (No AA Change)",
        ],
    )

    if "Synonymous" in in_type:
      st.metric("Predicted Coefficient (a)", "0.000", "Benign / Silent (a = 0)")
    else:
      feat_vec = np.array([[
          in_pos,
          1 if "DNA" in in_dbd else 0,
          1 if "Nonsense" in in_type else 0,
      ]])
      pred_a = float(rf_model.predict(feat_vec)[0])
      st.metric(
          "Predicted Coefficient (a)",
          f"{pred_a:.3f}",
          "High Risk Tier" if pred_a > 0.25 else "Moderate/Low Tier",
      )

    st.caption(
        "Model: Random Forest (100 Trees, Shuffled 5-Fold CV) | OOF R²:"
        f" {cv_r2_val:.3f} | OOF MAE: ±{cv_mae_val:.4f}"
    )

  with cs_col2:
    st.markdown("### 2. Dynamic Programming Fragment Alignment (O(m·n))")
    st.write(
        "Qısa DNT oxunuşunu WILD_TYPE_DNA üzərində ən yaxın pəncərə ilə"
        " müqayisə edir və nukleotid fərqini birbaşa kodon cədvəli ilə təyin"
        " edir."
        if is_az
        else (
            "Finds best local window in WILD_TYPE_DNA via Levenshtein DP and"
            " translates nucleotide mismatches directly via codon table."
        )
    )

    query_frag = (
        st.text_input(
            "Enter Short DNA Fragment (15-25 bp):", value="GTGAGGCACTGCCCCCAC"
        )
        .upper()
        .strip()
    )

    def dp_similarity(s1, s2):
      m, n = len(s1), len(s2)
      dp = np.zeros((m + 1, n + 1), dtype=int)
      for i in range(m + 1):
        dp[i][0] = i
      for j in range(n + 1):
        dp[0][j] = j
      for i in range(1, m + 1):
        for j in range(1, n + 1):
          cost = 0 if s1[i - 1] == s2[j - 1] else 1
          dp[i][j] = min(
              dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost
          )
      return max(0.0, (1 - dp[m][n] / max(m, n)) * 100)

    if st.button("Run DP Alignment"):
      L = len(query_frag)
      if L < 10:
        st.warning(
            "Ən azı 10 nukleotidlik fraqment daxil edin."
            if is_az
            else "Please enter at least 10 nucleotides."
        )
      else:
        t0 = time.perf_counter()
        best_sim, best_start = 0.0, 0
        for start in range(max(1, len(WILD_TYPE_DNA) - L + 1)):
          sim = dp_similarity(query_frag, WILD_TYPE_DNA[start : start + L])
          if sim > best_sim:
            best_sim, best_start = sim, start
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if best_sim < 75.0:
          st.warning(
              f"Uyğunluq tapılmadı (Maksimum oxşarlıq: {best_sim:.1f}% < 75%"
              " həddi)."
              if is_az
              else f"No reliable match found (Max similarity: {best_sim:.1f}% < 75% threshold)."
          )
        else:
          wt_win = WILD_TYPE_DNA[best_start : best_start + L]
          if wt_win == query_frag:
            st.success(
                f"Nəticə: **100% Normal Wild-Type TP53** (Mövqe / Position:"
                f" {best_start + 1}–{best_start + L} bp)"
            )
          elif len(wt_win) == len(query_frag):
            detected_codons = []
            for offset in range(L):
              if wt_win[offset] != query_frag[offset]:
                abs_idx = best_start + offset
                c_idx = abs_idx // 3
                c_start = c_idx * 3
                wt_c = WILD_TYPE_DNA[c_start : c_start + 3]
                mut_c_list = list(wt_c)
                mut_c_list[abs_idx % 3] = query_frag[offset]
                mut_c = "".join(mut_c_list)
                wt_aa = CODON_TABLE.get(wt_c, "?")
                mut_aa = CODON_TABLE.get(mut_c, "?")
                detected_codons.append(
                    f"**{wt_aa}{c_idx + 1}{mut_aa}** (`{wt_c}->{mut_c}`)"
                )
            st.error(
                f"Mutasiya Aşkarlandı ({best_sim:.1f}% lokal oxşarlıq):"
                f" {', '.join(detected_codons)}"
            )
          else:
            st.info(
                "İndel / Sürüşmə (Frameshift) fərqi aşkarlandı (Oxşarlıq:"
                f" {best_sim:.1f}%)."
            )
        st.info(
            f"Execution Time: **{elapsed_ms:.2f} ms** | Complexity: **O(m·n)**"
        )

st.divider()
with st.expander(
    "ℹ️ Metodologiya, Düsturlar və Elmi Məhdudiyyətlər (Ekspert Rəyləri Əsasında)"
    if is_az
    else "ℹ️ Methodology, Equations & Scientific Limitations (Per Expert Reviews)"
):
  if is_az:
    st.markdown("""
        **1. Riyazi Model və Metrikaların Tərifi:**
        * **Qompertz Həcm Tənliyi:** $V(t) = V_0 \\cdot \\exp\\left(\\frac{a}{b}(1 - e^{-bt})\\right)$, burada $V(t)$ şişin **həcmini (`mm³`)**, $V_0$ başlanğıc həcmi, $b=0.15$ təbii məhdudlaşdırıcı əmsalı, $a$ isə hipotetik böyümə əmsalını ifadə edir (sağlam toxuma və səssiz variantlar üçün $a = 0$).
        * **Şişin Ləngidilməsi (Suppression %):** Bioloji uyğun hədəfli inhibitor ($k_{drug}$) tətbiq edildikdə son şiş həcminin azalma faizi: $\\frac{V_{untreated} - V_{treated}}{V_{untreated}} \\times 100\\%$.

        **2. Elmi Məhdudiyyətlər (Scientific Limitations):**
        * Böyümə ($a$) və dərman inhibisiya ($k_{drug}$) əmsalları elmi ədəbiyyata əsaslanan **hipotetik *in silico* parametrlərdir**; real pasiyentlərdə şiş böyüməsi toxuma mikro-mühitindən və yanaşı mutasiyalardan asılıdır.
        * Maşın öyrənməsi modulu 30 variantlıq tədris cədvəli üzərində qarışdırılmış 5-qat çarpaz validasiya (*Shuffled 5-Fold CV*) ilə qiymətləndirilir və birbaşa klinik diaqnoz vasitəsi deyil.
        * **Elmi Məsləhətçilər:** NIH/NCI (*The TP53 Database*) tədqiqatçısı Dr. Kelvin Cesar De Andrade və AMEA Molekulyar Biologiya və Biotexnologiyalar İnstitutunun bioinformatiki Süleyman Hacızadənin tövsiyələri əsasında təkmilləşdirilmişdir.
        """)
  else:
    st.markdown("""
        **1. Mathematical Model & Metric Definitions:**
        * **Gompertz Volume Equation:** $V(t) = V_0 \\cdot \\exp\\left(\\frac{a}{b}(1 - e^{-bt})\\right)$, where $V(t)$ denotes tumor **volume (`mm³`)**, $V_0$ is initial volume, $b=0.15$ is the deceleration constant, and $a$ is the hypothetical proliferation rate ($a = 0$ for healthy tissue and silent variants).
        * **Volume Suppression (%):** Percentage reduction in final tumor volume under biologically matched targeted therapy ($k_{drug}$): $\\frac{V_{untreated} - V_{treated}}{V_{untreated}} \\times 100\\%$.

        **2. Scientific Limitations:**
        * Proliferation ($a$) and drug inhibition ($k_{drug}$) constants are **hypothetical *in silico* parameters**; *in vivo* tumor dynamics depend on tissue microenvironment and co-occurring mutations.
        * The Random Forest module is evaluated with shuffled 5-fold cross-validation on the 30-variant educational dataset and is strictly for research/educational simulation rather than clinical diagnosis.
        * **Scientific Acknowledgments:** Refined based on methodological feedback from Dr. Kelvin Cesar De Andrade (NIH/NCI *The TP53 Database*) and Suleiman Hajizadeh (Institute of Molecular Biology and Biotechnologies, ANAS).
        """)
