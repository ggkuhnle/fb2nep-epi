# FB2NEP: Nutritional Epidemiology & Public Health  

This repository hosts the **Nutritional Epidemiology** teaching materials for FB2NEP.  
It includes:

- 📓 **Notebooks** — Colab-ready, teaching key epidemiology concepts  
- 📊 **Synthetic dataset** — generated via `scripts/generate_dataset.py`  
- 📝 **Assessment 1 brief & template**

A rendered Quarto site with Colab launchers is available here:  
👉 [FB2NEP website](https://ggkuhnle.github.io/fb2nep-epi/)

---

## Notebooks

### Part 1 — Nutritional Epidemiology

| Notebook | Title |
|---|---|
| 1.03 | Introduction to Jupyter and Google Colab |
| 1.04 | Data collection and cleaning |
| 1.05 | Representativeness and sampling |
| 1.06 | Data exploration and "Table 1" |
| 1.07 | Data transformation |
| 1.08a | Regression modelling: core concepts (with a first look at DAGs) |
| 1.08b | Regression modelling: advanced topics *(optional)* |
| 1.09 | Regression modelling (Part 2): adjustment, confounding, interaction |
| 1.09a | Confounding and causal diagrams: worked examples *(companion to 1.09)* |
| 1.10 | Missing data and sensitivity analysis |
| 1.10b | Bayesian imputation *(optional)* |

### Part 2 — Public Health Nutrition

| Notebook | Title |
|---|---|
| 2.02 | DALYs and QALYs |
| 2.03 | Health inequalities |
| 2.04 | Case study: Salt reduction |
| 2.05 | Case study: Sugar reduction |
| 2.06 | Policy simulation and resource allocation |

---

## Structure

- `notebooks/` — interactive teaching notebooks (numbered & titled for clarity)
- `scripts/` — dataset generator & validator
- `metadata/` — data dictionary & provenance
- `assessment/` — Assessment 1 brief & template

---

## Quick start

- Open notebooks in Google Colab via the website, or clone locally:

```bash
git clone https://github.com/ggkuhnle/fb2nep-epi.git
cd fb2nep-epi
pip install -r requirements.txt
jupyter notebook notebooks/
```
