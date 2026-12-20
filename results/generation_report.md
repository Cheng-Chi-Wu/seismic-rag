# Seismic-RAG Generation, Citation & Faithfulness Report

- **Generator & Judge Model**: `claude-sonnet-4-6`
- **Retrieval Pipeline**: `6_section_hybrid_rerank_hdr` (`recall_k=20`, `final_k=8`, `threshold=1.0580`)

## 1. Aggregate Metrics (50 Golden Queries)

| Metric | Score |
|---|---:|
| Stage-1 Decoy Abstention | 8/10 (80.0%) |
| **Two-Stage Decoy Abstention (Stage-1 + LLM)** | **10/10 (100.0%)** |
| Two-Stage False Abstention (Answerable) | 0/40 (0.0%) |
| Citation ID Validity (0 invalid `[Cn]`) | 40/40 (100.0%) |
| Citation Presence (>=1 valid `[Cn]`) | 40/40 (100.0%) |
| Cited Page Overlaps Ground-Truth Source | 40/40 (100.0%) |
| LLM-Judge Faithfulness (`faithful`) | 39/40 (97.5%) (partial: 1, unfaithful: 0) |
| LLM-Judge Citation Support (`supported`) | 39/40 (97.5%) (partial: 1, unsupported: 0) |
| LLM-Judge Answer Correctness (`correct`) | 38/40 (95.0%) (partial: 2, incorrect: 0) |

## 2. Stratified 10-Question Audit Sample (For Manual Spot-Checking)

### `g_05` (factoid, abstained=False [none])
- **Question**: In FEMA P-749 Table 7-3, what Modified Mercalli Intensity (MMI) shaking level corresponds to Risk Category I, II, and III structures in SDC E?
- **Reference**: MMI IX or more intense shaking within a few kilometers of major active faults.
- **Model Output**: Based on [C7: fema_p749, Part B: Engineering Audience > Chapter 7: Determine Seismic Design Criteria > 7.4 Assign Seismic Design Category, p.103], in FEMA P-749 Table 7-3, **SDC E** applies to **Risk Category I, II, and III structures located within a few kilometers of major active faults capable of producing **MMI IX or more intense shaking**.
- **LLM Judge**: faithfulness=`faithful`, citation_support=`supported`, correctness=`correct` — The model answer accurately cites C7, which directly states that SDC E applies to Risk Category I, II, and III structures within a few kilometers of major active faults capable of producing MMI IX or more intense shaking, matching the reference answer.

### `g_08` (factoid, abstained=False [none])
- **Question**: In FEMA P-749 Section 8.6, what is the maximum allowable stability coefficient theta_max for P-delta instability?
- **Reference**: theta_max = 0.5 / (beta * Cd) <= 0.25 (Eq. 8-12).
- **Model Output**: Based on the retrieved context, in FEMA P-749 Section 8.6, the maximum allowable stability coefficient θ_max is given by:

**θ_max = 0.5 / (β · C_d) ≤ 0.25** [C1: fema_p749, Part B: Engineering Audience > Chapter 8: Design the Structure > 8.6 Check Drift and Stability, p.125]

where β is the ratio of the story shear demand under design seismic forces to the story shear strength, and C_d is the deflection amplification coefficient [C1: fema_p749, Part B: Engineering Audience > Chapter 8: Design the Structure > 8.6 Check Drift and Stability, p.125][C2: fema_p749, Part B: Engineering Audience > where:, p.124]. β can conservatively be assumed to equal **1.0** [C1: fema_p749, Part B: Engineering Audience > Chapter 8: Design the Structure > 8.6 Check Drift and Stability, p.125].

Key thresholds to note:
- If θ ≤ **0.1**: the structure has adequate stiffness/strength for stability, and no explicit P-delta consideration is required [C2: fema_p749, Part B: Engineering Audience > where:, p.124].
- If θ > **0.1** but ≤ θ_max: lateral force analysis must explicitly include P-delta effects [C2: fema_p749, Part B: Engineering Audience > where:, p.124].
- If θ **exceeds θ_max**: the structure is considered potentially unstable and must be **redesigned**, unless Nonlinear Response History Analysis (NLRHA) is used to demonstrate adequacy [C1: fema_p749, Part B: Engineering Audience > Chapter 8: Design the Structure > 8.6 Check Drift and Stability, p.125].

The hard upper cap of **0.25** on θ_max is a critical limit regardless of the computed value of 0.5/(β·C_d) [C1: fema_p749, Part B: Engineering Audience > Chapter 8: Design the Structure > 8.6 Check Drift and Stability, p.125].
- **LLM Judge**: faithfulness=`faithful`, citation_support=`supported`, correctness=`correct` — The model answer correctly states θ_max = 0.5/(β·Cd) ≤ 0.25 matching the reference answer, with all claims directly supported by the cited chunks, particularly C1 and C2.

### `g_14` (factoid, abstained=False [none])
- **Question**: In FEMA P-1050-1 Table 11.4-1, what is the default minimum value of Fa when Site Class D is selected without geotechnical data, and what is Fa for Site Class E at Ss = 0.75?
- **Reference**: Minimum Fa >= 1.2 for default Site Class D; for Site Class E at Ss = 0.75, Fa = 1.3.
- **Model Output**: ## Answer

**Default minimum Fa for Site Class D (without geotechnical data):**

When Site Class D is selected as the default site class per Section 11.4.2, the value of **Fa shall not be less than 1.2** [C1: fema_p1050_1, PART 1, PROVISIONS > Chapter 11, Seismic Design Criteria > Section 11.4.3 > 11.4.3 Site Coefficients and Risk-Targeted Maximum Considered Earthquake (MCER) Spectral Response Acceleration Parameters, p.53]. This minimum was introduced because, at higher shaking levels (Ss ≥ 1.0), Fa values for Site Class C exceed those for Site Class D, and the floor of 1.2 ensures the larger effective coefficient is captured when soil properties are insufficiently known [C3: fema_p1050_1, PART 2, COMMENTARY > C11.4.2 Site Class, p.228].

---

**Fa for Site Class E at Ss = 0.75:**

ABSTAIN (partial): The retrieved chunks do not include the actual numerical tabular values from **Table 11.4-1** for Site Class E at Ss = 0.75. The table is referenced in [C1: fema_p1050_1, PART 1, PROVISIONS > Chapter 11, Seismic Design Criteria > Section 11.4.3 > 11.4.3 Site Coefficients and Risk-Targeted Maximum Considered Earthquake (MCER) Spectral Response Acceleration Parameters, p.53] but its cell-level data are not reproduced in any of the provided excerpts. The chunks note that for Site Class E at Ss ≥ 1.0 the provision directs users to "See Sec. 11.4.7" rather than giving a standard tabulated value [C2: fema_p1050_1, PART 2, COMMENTARY > Commentary to Chapter 11, Seismic Design Commentary > C11.4 SEISMIC GROUND MOTION VALUES > C11.4.3 Site Coefficients and Risk-Targeted Maximum Considered Earthquake (MCER) Spectral Response Acceleration Parameters, p.230], but no specific Fa value at Ss = 0.75 for Site Class E is present in the retrieved context. The actual table contents would need to be consulted directly to answer this part of the question.
- **LLM Judge**: faithfulness=`faithful`, citation_support=`supported`, correctness=`partial` — The model correctly identifies Fa ≥ 1.2 for default Site Class D with proper citations, but abstains on the Site Class E Ss=0.75 value (Fa=1.3) because the table data was not in the retrieved chunks, making the answer only partially correct compared to the reference.

### `g_23` (factoid, abstained=False [none])
- **Question**: In FEMA P-1050-1 Section 17.5.3.1, what equation determines the maximum lateral displacement DM of a seismic isolation system?
- **Reference**: DM = (g * SM1 * TM) / (4 * pi^2 * BM) (Eq. 17.5-1).
- **Model Output**: ## Maximum Lateral Displacement D_M (Section 17.5.3.1)

Per FEMA P-1050-1 Section 17.5.3.1, the maximum displacement **D_M** of the seismic isolation system is determined using **Eq. 17.5-1** [C1: fema_p1050_1, PART 1, PROVISIONS > 17.5.3.1 Maximum Displacement, p.104]:

$$D_M = \frac{g \, S_{M1} \, T_M}{4\pi^2 B_M}$$

where:
- **g** = gravitational acceleration
- **S_M1** = MCER spectral acceleration parameter at 1-second period
- **T_M** = effective period of the isolated structure at maximum displacement, determined by Eq. 17.5-2 [C6: fema_p1050_1, PART 1, PROVISIONS > 17.5.3.2 Effective Period at the Maximum Displacement, p.104]
- **B_M** = damping modification factor at the maximum displacement

This equation is applied using **both upper-bound and lower-bound** isolation system properties, in the most critical direction of horizontal response [C1: fema_p1050_1, PART 1, PROVISIONS > 17.5.3.1 Maximum Displacement, p.104]. The use of MCER-level ground motions (characterized by S_M1) as the basis reflects the MCER-only design basis introduced in the 2015 provisions, with D_M and B_M determined separately for upper- and lower-bound properties [C8: fema_p1050_1, PART 2, COMMENTARY > C17.5.3.1 Maximum MCER Displacements, p.468].
- **LLM Judge**: faithfulness=`faithful`, citation_support=`supported`, correctness=`correct` — The model answer correctly identifies Eq. 17.5-1 and its components, all supported by the retrieved chunks, matching the reference answer exactly.

### `g_26` (comparative, abstained=False [none])
- **Question**: Compare how FEMA P-749 introduces weak-story / soft-story failures in Chapter 4 versus the quantitative stiffness threshold and SDC prohibition in Chapter 8.
- **Reference**: Chapter 4 describes weak/soft story mechanisms from Loma Prieta (p.62-63) and retrofit ordinances; Chapter 8 defines weak story irregularity and prohibits it in SDC E/F where story stiffness < 80% of the story above.
- **Model Output**: ## Comparison: Chapter 4 (General Audience) vs. Chapter 8 (Engineering Audience) on Weak/Soft-Story Failures

### Chapter 4 — Conceptual/Qualitative Introduction

Chapter 4 introduces weak and soft stories as part of a broader discussion of **structural irregularity**, aimed at a general audience. It describes the phenomenon qualitatively:

- A story with **less stiffness or strength than stories above** constitutes a weak or soft story irregularity [C1: fema_p749, Part A: General Audience > Chapter 4: Key Features of Earthquake-Resistant Building Design > 4.1 Earthquake-Resistant Structures > 4.1.3 Adequate Stiffness and Strength, p.63].
- Illustrated examples include first-story columns that are smaller than wall piers above (soft/weak story) and taller, more flexible first-story columns that attract higher bending forces [C3: fema_p749, Part A: General Audience > Chapter 4: Key Features of Earthquake-Resistant Building Design > 4.1 Earthquake-Resistant Structures > 4.1.4 Regularity, p.64].
- The consequence is framed in terms of **concentrated damage and collapse potential**, contrasted with regular structures that dissipate earthquake energy uniformly [C4: fema_p749, Part A: General Audience > 4.1.4 Regularity, p.63].
- Real-world impact is conveyed via Figure 4-8 (a San Francisco apartment building leaning after the 1989 Loma Prieta Earthquake) and a note that some jurisdictions have mandated retrofits [C1: fema_p749, Part A: General Audience > Chapter 4: Key Features of Earthquake-Resistant Building Design > 4.1 Earthquake-Resistant Structures > 4.1.3 Adequate Stiffness and Strength, p.63].

No numerical thresholds are provided in Chapter 4.

---

### Chapter 8 — Quantitative Thresholds and Code Prohibitions

Chapter 8, written for engineers, provides **precise quantitative definitions and regulatory consequences**:

| Irregularity Type | Quantitative Threshold | SDC Prohibition |
|---|---|---|
| **Soft story** | Story stiffness < that of stories above (extreme: **< 60% of story above**) | Extreme soft story prohibited in **SDC E and F** [C5: fema_p749, Part B: Engineering Audience > New in ASCE/SEI 7-22: Removal of Extreme Torsional Irregularity, p.113] |
| **Weak story** | Story lateral strength substantially less than adjacent stories (extreme: story stiffness **< 80% of story above**) | Weak story and extreme weak story prohibited in **SDC E and F** [C2: fema_p749, Part B: Engineering Audience > Figure 8-9 Example of an in-plane discontinuity irregularity., p.114] |

Chapter 8 also distinguishes that weak-story and soft-story irregularities **often accompany each other but do not always co-occur** [C2: fema_p749, Part B: Engineering Audience > Figure 8-9 Example of an in-plane discontinuity irregularity., p.114], a nuance absent from Chapter 4.

---

### Summary

Chapter 4 uses photographs, conceptual descriptions, and real earthquake examples to make weak/soft-story failures accessible to non-engineers [C1: fema_p749, Part A: General Audience > Chapter 4: Key Features of Earthquake-Resistant Building Design > 4.1 Earthquake-Resistant Structures > 4.1.3 Adequate Stiffness and Strength, p.63][C3: fema_p749, Part A: General Audience > Chapter 4: Key Features of Earthquake-Resistant Building Design > 4.1 Earthquake-Resistant Structures > 4.1.4 Regularity, p.64][C4: fema_p749, Part A: General Audience > 4.1.4 Regularity, p.63], while Chapter 8 operationalizes the same concepts with specific stiffness ratios (60% and 80% thresholds) and enforceable prohibitions tied to Seismic Design Categories E and F [C2: fema_p749, Part B: Engineering Audience > Figure 8-9 Example of an in-plane discontinuity irregularity., p.114][C5: fema_p749, Part B: Engineering Audience > New in ASCE/SEI 7-22: Removal of Extreme Torsional Irregularity, p.113].
- **LLM Judge**: faithfulness=`partial`, citation_support=`partial`, correctness=`partial` — The model correctly captures Chapter 4's qualitative treatment and Chapter 8's SDC E/F prohibitions, but misattributes the 80% threshold to weak-story stiffness (C2 actually states it as a stiffness condition for weak-story prohibition, conflating strength and stiffness definitions), and the table's framing of the 80% threshold as a stiffness ratio for weak story is not fully supported by the retrieved chunks, which describe weak story primarily in terms of lateral strength rather than stiffness.

### `g_31` (comparative, abstained=False [none])
- **Question**: Compare the seismic performance goals for structural systems versus nonstructural components under MCE ground motions in FEMA P-1050-1 Commentary.
- **Reference**: Structures have an implicit goal of low collapse probability under MCE/MCER; nonstructural components are designed for design earthquake ground motions and have no implicit MCE performance goal in Chapter 13.
- **Model Output**: ## Comparison of Seismic Performance Goals: Structural Systems vs. Nonstructural Components Under MCE Ground Motions

### Structural Systems

For **structural systems**, the primary performance goal under MCE ground motions is **collapse prevention**. Specifically:

- Ordinary structures (Risk Category II) are implicitly designed for a **low probability of collapse when subjected to MCE ground motions** [C2: fema_p1050_1, PART 2, COMMENTARY > C13.1 GENERAL, p.333].
- More precisely, recent studies (FEMA P-695) suggest a **10% chance of collapse with shaking at the MCE level**, which is considered roughly equivalent to the originally intended less-than-1% chance of collapse in a 50-year period [C6: fema_p1050_1, 2.1 COMMENTARY TO THE INTENT, p.42].
- The design earthquake (DE) is defined as **two-thirds of the MCE**, with the structural design performed at the DE level, while the collapse performance target is benchmarked against the MCE [C5: fema_p1050_1, PART 2, COMMENTARY > C12.13.8 Requirements for Structure Foundations on Liquefiable Sites, p.321].

### Nonstructural Components

For **nonstructural components**, the situation is fundamentally different:

> *"In contrast to structures, which are implicitly designed for a low probability of collapse when subjected to the maximum considered earthquake (MCE) ground motions, **there are no implicit performance goals associated with the MCE for nonstructural components**."* [C2: fema_p1050_1, PART 2, COMMENTARY > C13.1 GENERAL, p.333]

- Nonstructural components are designed for **design earthquake (DE) ground motions** (not MCE) [C2: fema_p1050_1, PART 2, COMMENTARY > C13.1 GENERAL, p.333], [C1: fema_p1050_1, INTENT > 1.1.3 Hazardous Materials, p.41].
- Performance goals for nonstructural components are adjusted via **component importance factors** rather than MCE-level benchmarks [C1: fema_p1050_1, INTENT > 1.1.3 Hazardous Materials, p.41].
- Functionality objectives for nonstructural components are also tied to the **DE ground motion**, with no specified probability of meeting that expectation [C3: fema_p1050_1, INTENT > 1.1.5 Functionality of Critical or Essential Facilities, p.41].

### Summary Table

| Aspect | Structural Systems | Nonstructural Components |
|---|---|---|
| Governing ground motion | MCE (implicit collapse check) | DE (design basis) |
| Explicit MCE performance goal | Yes — low probability of collapse | **No implicit MCE performance goal** [C2: fema_p1050_1, PART 2, COMMENTARY > C13.1 GENERAL, p.333] |
| Performance adjustment mechanism | Risk Category / Importance Factor | Component Importance Factor [C1: fema_p1050_1, INTENT > 1.1.3 Hazardous Materials, p.41] |
| Probability benchmark | ~10% collapse probability at MCE [C6: fema_p1050_1, 2.1 COMMENTARY TO THE INTENT, p.42] | Not specified [C3: fema_p1050_1, INTENT > 1.1.5 Functionality of Critical or Essential Facilities, p.41] |

This represents a significant asymmetry in the framework: structural collapse risk is explicitly benchmarked against MCE, while nonstructural performance is only formally governed at the DE level [C2: fema_p1050_1, PART 2, COMMENTARY > C13.1 GENERAL, p.333].
- **LLM Judge**: faithfulness=`faithful`, citation_support=`supported`, correctness=`correct` — The model answer accurately captures the key distinction from C2 that structures have an implicit low-collapse-probability goal under MCE while nonstructural components have no implicit MCE performance goals, and all cited claims are directly supported by the referenced chunks.

### `g_34` (comparative, abstained=False [none])
- **Question**: Compare the vertical seismic load effect Ev in FEMA P-1050-1 Section 12.4.2.2 with the historical 2/3 horizontal-to-vertical ground motion assumption discussed in Commentary C23.1.1.
- **Reference**: Section 12.4.2.2 sets Ev = 0.2*SDS*D (with exceptions for SDC B and soil-foundation interface); C23.1.1 explains why vertical ground motion cannot simply be taken as 2/3 of horizontal across all periods because vertical motion has higher short-period spectral content.
- **Model Output**: ## Comparison of *E*v (Section 12.4.2.2) and the Historical 2/3 V/H Assumption (Commentary C23.1.1)

### The Current *E*v Formula

Per FEMA P-1050-1 Section 12.4.2.2, the vertical seismic load effect is defined as:

> ***E*v = 0.2 *S*DS *D*** [C2: fema_p1050_1, PART 1, PROVISIONS > 12.4.2.2 Vertical Seismic Load Effect, p.59]

where *S*DS is the design spectral response acceleration at short periods and *D* is the dead load effect. It may be taken as zero when *S*DS ≤ 0.125 or when evaluating soil–structure interface demands at foundations [C1: fema_p1050_1, PART 2, COMMENTARY > C12.4.2.2 Vertical Seismic Load Effect, p.267].

---

### The Historical 2/3 Assumption

Commentary C23.1.1 notes that **historically, the amplitude of vertical ground motion was inferred to be two-thirds (2/3) of the amplitude of horizontal ground motion** — a simple, period- and distance-independent scalar ratio [C4: fema_p1050_1, PART 2, COMMENTARY > C23.1.1 General, p.535]. However, that commentary documents that this assumption is **not valid in many situations** because:
- Vertical ground motion has proportionally **more short-period (high-frequency) spectral content** than horizontal motion, and this difference grows with softer soils; and
- Vertical ground motion **attenuates faster** than horizontal motion, with the difference increasing at closer distances [C4: fema_p1050_1, PART 2, COMMENTARY > C23.1.1 General, p.535].

---

### How *E*v = 0.2 *S*DS *D* Relates to the 2/3 Assumption

Commentary C12.4.2 provides the explicit rationalization linking the two:

> *"…one possible way to rationalize the selection of the 0.2 S*DS *value is to recognize that it is equivalent to **(2/3)(0.3)*S*DS**, where the 2/3 factor represents the often-assumed ratio between the vertical and horizontal components of motion, and the 0.3 factor represents the 30% in the 100%-to-30% orthogonal load combination rule used for horizontal motions."* [C7: fema_p1050_1, PART 2, COMMENTARY > C12.4.2 Seismic Load Effect, p.266]

So the **0.2 *S*DS coefficient embeds the historical 2/3 V/H ratio**, combined with the 30% orthogonal combination factor, producing: (2/3) × (0.3) = **0.20**.

---

### Key Distinction

| Aspect | *E*v = 0.2 *S*DS *D* | Historical 2/3 Assumption |
|---|---|---|
| Basis | Consensus engineering judgment; implicitly encodes 2/3 × 0.3 [C6: fema_p1050_1, PART 2, COMMENTARY > C12.4.2 Seismic Load Effect, p.266][C7: fema_p1050_1, PART 2, COMMENTARY > C12.4.2 Seismic Load Effect, p.266] | Simple scalar ratio of vertical to horizontal PGA [C4: fema_p1050_1, PART 2, COMMENTARY > C23.1.1 General, p.535] |
| Spectral variation | Uses *S*DS (short-period anchor) as a proxy [C2: fema_p1050_1, PART 1, PROVISIONS > 12.4.2.2 Vertical Seismic Load Effect, p.59] | Ignores period- and distance-dependence [C4: fema_p1050_1, PART 2, COMMENTARY > C23.1.1 General, p.535] |
| Validity | Deemed "adequate" as an equivalent static coefficient [C7: fema_p1050_1, PART 2, COMMENTARY > C12.4.2 Seismic Load Effect, p.266] | Shown to be **invalid** in many situations by modern ground motion studies [C4: fema_p1050_1, PART 2, COMMENTARY > C23.1.1 General, p.535] |
| Explicit vertical spectra | Available in Chapter 23 for more critical applications [C7: fema_p1050_1, PART 2, COMMENTARY > C12.4.2 Seismic Load Effect, p.266] | Not spectrum-based |

In summary, *E*v = 0.2 *S*DS *D* is a simplified equivalent static representation that implicitly
- **LLM Judge**: faithfulness=`faithful`, citation_support=`supported`, correctness=`correct` — The model answer accurately captures all key points from the retrieved chunks: the Ev formula, its exceptions, the historical 2/3 assumption's invalidity, the rationalization linking 0.2SDS to (2/3)(0.3)SDS, and the spectral content differences, all with correctly matched citations.

### `g_40` (comparative, abstained=False [none])
- **Question**: Compare how FEMA P-749 Section 10.3 introduces soil-structure interaction (SSI) concepts with the analytical SSI requirements in FEMA P-1050-1 Section 19.1.1.
- **Reference**: P-749 Sec. 10.3 explains SSI alters free-field vs. foundation motion, increases effective period, and adds radiation damping via springs/dashpots or nonlinear soil FEM; P-1050-1 Sec. 19.1.1 requires modeling horizontal/vertical/rotational soil flexibility using upper and lower bound stiffnesses.
- **Model Output**: ## Comparison of SSI Introductions: FEMA P-749 §10.3 vs. FEMA P-1050-1 §19.1.1

### FEMA P-749 §10.3 — Conceptual Introduction

FEMA P-749 §10.3 introduces SSI from a **qualitative, educational standpoint**, aimed at explaining the physical phenomena to an engineering audience [C4: fema_p749, Part B: Engineering Audience > 10.3 Soil-Structure Interaction, p.146]. Key conceptual points include:

- **Fixed-base assumption critique**: Most seismic analysis treats structures as fixed to the ground, which is described as "a significant simplification" given that soils are deformable with modest strength [C4: fema_p749, Part B: Engineering Audience > 10.3 Soil-Structure Interaction, p.146].
- **Kinematic effects explained intuitively**: The document uses an analogy — the presence of a structure affects ground motion "in much the same way that the presence of a boat in water affects the motion of the water immediately surrounding the boat" [C4: fema_p749, Part B: Engineering Audience > 10.3 Soil-Structure Interaction, p.146].
- **Empirical observation**: Strong motion instrument pairs (foundation vs. free field) confirm that foundation shaking is "often different and less intense" than free-field shaking [C4: fema_p749, Part B: Engineering Audience > 10.3 Soil-Structure Interaction, p.146].
- **Practical motivation**: SSI can yield **more economical designs** and better account for foundation deformation [C4: fema_p749, Part B: Engineering Audience > 10.3 Soil-Structure Interaction, p.146].
- **Code reference**: It notes that ASCE/SEI 7-22 Chapter 19 provides the governing SSI criteria, and that both rigorous (modified ground motion) and simpler (closed-form period lengthening/damping) procedures are available, though **SSI use is not required** [C3: fema_p749, Part B: Engineering Audience > Chapter 10: Special Considerations > 10.3 Soil-Structure Interaction, p.147].

---

### FEMA P-1050-1 §19.1.1 — Analytical/Regulatory Requirements

FEMA P-1050-1 §19.1.1 shifts to **prescriptive analytical requirements** [C2: fema_p1050_1, PART 1, PROVISIONS > 19.1.1 Scope, p.149]:

- **Permissive but structured**: SSI consideration is *permitted*, not required, and may be used with the ELF Procedure (§19.2.1), Modal Analysis Procedure (§19.2.2), or Response History Procedure (Chapter 16) [C2: fema_p1050_1, PART 1, PROVISIONS > 19.1.1 Scope, p.149].
- **Modeling requirements**: The analytical model **shall directly incorporate horizontal, vertical, and rotational foundation and soil flexibility** [C2: fema_p1050_1, PART 1, PROVISIONS > 19.1.1 Scope, p.149].
- **Bounding analysis**: Both **upper and lower bound** estimates of foundation/soil stiffnesses per §12.13.3 must be considered; the case producing the **lesser reduction or greater amplification** in response governs design [C2: fema_p1050_1, PART 1, PROVISIONS > 19.1.1 Scope, p.149].
- **Interaction with §12.8.1.3**: When Chapter 19 SSI provisions are used, the cap on S_s in §12.8.1.3 **shall not apply** — this prevents double-counting SSI benefits already embedded in that cap [C1: fema_p1050_1, PART 2, COMMENTARY > Commentary to Chapter 19, Soil-Structure Interaction for Seismic Design > C19.1 GENERAL, p.502][C2: fema_p1050_1, PART 1, PROVISIONS > 19.1.1 Scope, p.149].
- **Inertial and kinematic effects**: The commentary clarifies that the provisions address radiation damping, soil hysteretic damping, base slab averaging, and embedment effects, with kinematic interaction modifying the free-field spectrum into a foundation-input spectrum [C1: fema_p1050_1, PART 2, COMMENTARY > Commentary to Chapter 19, Soil-Structure Interaction for Seismic Design > C19.1 GENERAL, p.502].

---

### Summary Comparison

| Aspect | FEMA P-749 §10.3 | FEMA P-1050-1 §19.1.1 |
|---|---|---|
| **Purpose** | Conceptual education | Regulatory/analytical requirements |
| **SSI mandatory?** | No [C
- **LLM Judge**: faithfulness=`faithful`, citation_support=`supported`, correctness=`correct` — The model answer accurately draws from C4 and C3 for P-749's conceptual introduction (fixed-base critique, boat analogy, free-field vs. foundation motion, optional use) and from C2 and C1 for P-1050-1's analytical requirements (horizontal/vertical/rotational flexibility, upper/lower bound stiffnesses, §12.8.1.3 prohibition), matching the reference answer's key points with proper citations.

### `g_47` (decoy, abstained=True [llm_abstain])
- **Question**: What is the prequalified Reduced Beam Section (RBS) flange cut radius formula for special steel moment connections in ANSI/AISC 358?
- **Model Output**: ABSTAIN: The retrieved context chunks do not contain the specific RBS flange cut radius formula from ANSI/AISC 358. While [C1] references AISC 358 as the standard providing prequalified connection criteria for special and intermediate steel moment frames, none of the retrieved excerpts include the geometric/mathematical formula for the reduced beam section flange cut radius (typically expressed in terms of beam flange width, *b_f*, and other dimensional parameters). The specific RBS design equations from ANSI/AISC 358 are not present in any of the provided context chunks.

### `g_48` (decoy, abstained=True [llm_abstain])
- **Question**: What exact tsunami inundation map return period and flow depth velocity multiplier are specified for coastal evacuation towers in FEMA P-749?
- **Model Output**: ABSTAIN: The retrieved context chunks from FEMA P-749 do not contain specific details about tsunami inundation map return periods or flow depth velocity multipliers for coastal evacuation towers. The chunks only reference FEMA P-646 as the relevant guideline for vertical evacuation structure design [C5], and briefly describe general tsunami hazard and ASCE/SEI 7-22 tsunami design criteria [C8], but do not provide the specific numerical values requested (return period for inundation maps or flow depth velocity multipliers).
