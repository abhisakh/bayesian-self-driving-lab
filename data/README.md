# Data for case study 2 (real corrosion data)

## `raw/wurger2021_cpMg220_IE.csv`

Extracted from **Supplementary Table 2** of

> T. Würger, D. Mei, B. Vaghefinazari, D. A. Winkler, S. V. Lamaka,
> M. L. Zheludkevich, R. H. Meißner, C. Feiler, "Exploring structure-property
> relationships in magnesium dissolution modulators", *npj Materials
> Degradation* **5**, 2 (2021), doi:10.1038/s41529-020-00148-z (open access, CC BY 4.0).

Extracted automatically from the PDF text, then checked by eye.

| Column | Meaning |
|---|---|
| `compound` | name as printed in the table |
| `smiles` | SMILES string as printed (**not yet validated**: see below) |
| `IE_exp` | measured inhibition efficiency in %, on commercially pure Mg with 220 ppm Fe (CPMg220), hydrogen-evolution test; empty if not measured |
| `IE_exp_sd` | the ± value where the paper gives one (17 compounds, repeat measurements) |
| `IE_KRR_pred` | the paper's own model prediction for untested compounds (**not a measurement**; not to be used as data) |

- 152 rows; **88 with a measured IE** (78 training + 10 blind-test compounds in the paper).
- IE ranges from −96 % (accelerates corrosion) to +98 % (strong inhibitor).
- No molecular descriptors are included; they must be computed from the SMILES.

### Known issues (to resolve before use)

- Some printed SMILES look wrong, e.g. *Glycolic acid* is printed as `C(=O)(C)CO`
  (that is hydroxyacetone; glycolic acid is `OCC(=O)O`), and *Diglycolic acid*
  as `C(=O)(C)COCC(=O)C`. Every SMILES must be validated (e.g. with RDKit,
  checking names against PubChem) before descriptors are computed.
- *5-Methoxyisophthalic acid* appears twice (both unmeasured).
