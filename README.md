# Adversarial Evasion of an ML-Based NIDS

ECS 271 (Machine Learning & Discovery), UC Davis, Fall 2026.

**Team:** Keena Vasiloff, Nadav Weinberger, Uriel Segev

We train a deep neural network (MLP) to detect malicious network flows in UNSW-NB15, then attack it with gradient-based adversarial examples that make malicious flows evade detection.

## Repo layout

```
nids_adversarial.ipynb     main notebook
scripts/download_data.py   gets the UNSW-NB15 CSVs into data/
data/                      dataset (git-ignored, not redistributed)
results/                   saved metrics (JSON)
requirements.txt
```

## Getting the data

The dataset is not in this repo. UNSW-NB15 is free for academic research use, and we don't redistribute it.

From Kaggle:

```
python scripts/download_data.py
```

Or from the official UNSW download: get the "Training and Testing Sets" folder from the [UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset), then:

```
python scripts/download_data.py --from path/to/downloaded/folder
```

The script checks the row counts against the official sizes (175,341 training, 82,332 testing).

## Running

**Locally:** install PyTorch for your platform from pytorch.org, then `pip install -r requirements.txt`. Open the notebook and run the Setup cell. It uses CUDA, Apple MPS, or CPU, whichever is available.

**Colab:** File → Open notebook → GitHub tab → this repo. The Setup cell mounts Google Drive and reads the data from the shared `ECS271-Project/data` folder. Results are saved to `ECS271-Project/results` on Drive.

## Dataset citation

- N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," Military Communications and Information Systems Conference (MilCIS), IEEE, 2015.
- N. Moustafa and J. Slay, "The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set," Information Security Journal: A Global Perspective, 2016.
