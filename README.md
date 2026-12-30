# Predicting BACE-1 activity from molecular structure

How well can a model recognise an active compound when it has never seen its core chemical structure? I explored that question using 1,513 molecules from the MoleculeNet BACE dataset.

The biggest difference in my results came from how I represented each molecule. With the same Random Forest algorithm, test ROC-AUC rose from **0.7949 with nine molecular descriptors to 0.9043 with Morgan fingerprints**. Switching from XGBoost to Random Forest on the fingerprints made a much smaller difference.

[View the analysis notebook](Drug_Activity_Prediction.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/eevx/Drug-Activity-Prediction/blob/main/Drug_Activity_Prediction.ipynb)

## How I split the data

A random split can put close chemical relatives on opposite sides of the train and test boundary. That would make it hard to tell how well the model handles an unfamiliar molecular framework.

I used RDKit to group molecules by their Murcko scaffold, the core framework of rings and connecting chains. I then shuffled the 671 unique scaffolds with a fixed seed of 42 and assigned each group to a single split.

| Split | Scaffolds | Molecules |
| --- | ---: | ---: |
| Training | 469 | 1,081 |
| Validation | 101 | 238 |
| Test | 101 | 194 |

The full dataset contains 691 compounds labelled active and 822 labelled inactive against BACE-1. These labels describe activity in the dataset. They don't establish whether a compound would be effective in patients.

## What changed the predictions?

I compared three classifiers on the same fingerprint features. To isolate the effect of the molecular representation, I also trained a Random Forest on nine descriptors using the same split.

| Model | Molecular features | Test ROC-AUC | Test average precision |
| --- | --- | ---: | ---: |
| Random Forest | Morgan fingerprints | **0.9043** | **0.8908** |
| XGBoost | Morgan fingerprints | 0.8940 | 0.8885 |
| Logistic Regression | Morgan fingerprints | 0.8545 | 0.8366 |
| Random Forest | Nine descriptors | 0.7949 | 0.7783 |

ROC-AUC measures how well the model ranks active compounds above inactive ones. The notebook labels the last metric PR-AUC and calculates it with scikit-learn's `average_precision_score`, which summarises precision across recall levels for the active class.

The descriptors capture properties such as molecular weight, LogP and polar surface area. The 2,048-bit Morgan fingerprints encode local arrangements of atoms within a radius of two bonds. On this split, those local patterns helped even the simplest classifier. Logistic Regression with fingerprints scored higher on both metrics than Random Forest with descriptors.

## What I could infer from the model

I used feature importance and SHAP to examine which fingerprint bits influenced individual predictions. RDKit helped me trace selected bits back to local molecular environments. Different environments can map to the same bit, so a high importance score alone can't establish a chemical mechanism.

The test set covers 101 unseen scaffolds, but the results come from one split and limited tuning. In particular, the small gap between Random Forest and XGBoost could change with a different set of held-out scaffolds. I'd repeat the comparison across several scaffold splits and check the results on an independent dataset before choosing a model for a new collection of compounds.

## Running the notebook

Open the notebook in Colab and run the cells in order. It installs RDKit, XGBoost and SHAP, downloads the BACE data from DeepChem, and produces the comparison tables and interpretation plots. The final prediction example returns a class label and an estimated probability for a SMILES string.

For a local Jupyter session, the notebook also uses NumPy, pandas, Matplotlib, seaborn and scikit-learn.

## Data source

[MoleculeNet](https://moleculenet.org/) · [DeepChem dataset documentation](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html) · [BACE data file](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv)
