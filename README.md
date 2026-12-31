##
![](main-figure.png)

# HTS-GNN

A pipeline for retrieving, preprocessing, and training graph neural networks (GNNs) on publicly available high-throughput screening (HTS) data.

## Overview

`hts-gnn` provides a combined workflow for building molecular GNN models from publicly accessible HTS campaigns. The repository brings together three main stages:

1. **Data acquisition:** Retrieve screening data and associated molecular information from PubChem BioAssay.
2. **Data preprocessing:** Clean and prepare assay data, transform activity measurements, and generate training, validation, and test datasets.
3. **Model training and prediction:** Train GNN models on molecular structures and use trained models to generate predictions for held-out compounds.

The repository is designed to make it easier to move from publicly available experimental screening data to trained molecular machine learning models.

The codebase was developed using a combination of ideas and implementations from David Buterez's [`mf-pcba`](https://github.com/davidbuterez/mf-pcba) and [`multi-fidelity-gnns-for-drug-discovery-and-quantum-mechanics`](https://github.com/davidbuterez/multi-fidelity-gnns-for-drug-discovery-and-quantum-mechanics) repositories. These projects provide the foundation for the data handling and multi-fidelity GNN approaches used here. This repository combines and adapts those components into a more direct workflow for working with individual public HTS campaigns.

## Example dataset: APOBEC3A

The included example uses publicly available HTS data targeting **APOBEC3A (A3A)**, a human cytidine deaminase encoded by the *APOBEC3A* gene.

### Why APOBEC3A?

APOBEC3A is an important enzyme in cancer biology. Although APOBEC family enzymes have normal roles in innate immunity, APOBEC3A can also introduce mutations into cellular DNA through cytidine deamination. APOBEC-associated mutational signatures are prevalent across multiple cancer types, and APOBEC3A has been identified as an important contributor to cancer-associated mutagenesis.

Consequently, identifying small molecules that inhibit APOBEC3A is of interest for understanding and potentially modulating APOBEC-associated mutagenesis.

### PubChem assay data

The example data originate from the Sanford-Burnham Center for Chemical Genomics and are publicly available through [PubChem BioAssay](https://pubchem.ncbi.nlm.nih.gov/).

Two assays are used:

| PubChem AID | Screening type | Description |
|---|---|---|
| [493011](https://pubchem.ncbi.nlm.nih.gov/bioassay/493011) | Primary screen | Single-dose high-throughput screening for APOBEC3A inhibitors |
| [504724](https://pubchem.ncbi.nlm.nih.gov/bioassay/504724) | Confirmatory screen | Dose-response confirmation of APOBEC3A inhibitor candidates |

The primary assay measures compound activity at a single concentration. The confirmatory assay evaluates selected compounds across a range of concentrations to provide dose-response measurements, including IC50 values.

Both datasets are retrieved from PubChem using the repository's data acquisition script. The example workflow downloads the primary screen's activity measurements and the confirmatory screen's dose-response measurements, although the currently provided training example uses the primary screen only.

## Multi-fidelity screening workflow

HTS campaigns commonly use screening cascades in which compounds are evaluated at different stages.

A typical workflow begins with a large primary screen, often conducted at a single concentration, followed by smaller confirmatory screens that provide more detailed measurements. These stages differ in throughput, cost, and experimental resolution.

This creates a multi-fidelity learning problem:

- **Primary screening:** A larger dataset with relatively inexpensive, lower-resolution measurements.
- **Confirmatory screening:** A smaller dataset with more detailed measurements, such as dose-response-derived IC50 values.

The repository includes code for both stages of this workflow:

1. Training a GNN using primary HTS screening data.
2. Fine-tuning a pretrained model using confirmatory screening data.

The intended approach is to first learn molecular representations from the larger primary screening dataset and then adapt the model to the smaller confirmatory dataset.

The A3A example includes both the primary and confirmatory assay data, but currently demonstrates only the primary-screen training workflow. The confirmatory fine-tuning script is included for users interested in extending the example to the second screening stage.

## Installation

The project uses Conda to manage its Python environment.

### 1. Clone the repository

```bash
git clone https://github.com/jlmartin3/hts-gnn.git
cd hts-gnn
```

### 2. Create the Conda environment

```bash
conda env create -f environment.yml
```

### 3. Activate the environment

```bash
conda activate hts-gnn
```

### 4. Verify the installation

```bash
python -c "import torch, torch_geometric, rdkit; print('PyTorch:', torch.__version__); print('PyG:', torch_geometric.__version__); print('RDKit:', rdkit.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The supplied environment specification includes the Python dependencies, PyTorch, and PyTorch Geometric.

The environment was successfully recreated and tested on the Linux system described below. CUDA-enabled training requires a compatible NVIDIA GPU and driver.

An additional `conda-linux-64-explicit.txt` file is provided as a platform-specific package specification for Linux x86-64 systems.

## Example workflow: APOBEC3A

The following commands demonstrate the complete primary-screen workflow using the included A3A example.

### 1. Retrieve assay data

The `pubchem_retrieve.py` script downloads the primary and confirmatory assay data from PubChem.

```bash
python pubchem_retrieve.py \
    --AID "493011" \
    --list_of_sd_cols "%Activity at 20 uM" \
    --list_of_dr_cols "IC50_Mean" \
    --transform_dr "pXC50" \
    --AID_DR "504724" \
    --save_dir retrieved_data
```

This retrieves:

- Single-dose activity measurements from AID 493011.
- Dose-response measurements from AID 504724.
- Associated molecular information and assay data.

The retrieved files are organized under:

```text
retrieved_data/
└── AID504724-493011/
    ├── SD.csv
    ├── DR.csv
    └── metadata.json
```

### 2. Clean and split the primary-screen data

The `data_splitting.py` script prepares the primary-screen dataset and generates training, validation, and test splits.

```bash
python data_splitting.py \
    --input retrieved_data/AID504724-493011/SD.csv \
    --output-dir split_data/AID504724-493011 \
    --seed 123777
```

The resulting directory structure is:

```text
split_data/
└── AID504724-493011/
    └── SD/
        ├── train.csv
        ├── validate.csv
        └── test.csv
```

### 3. Train a primary-screen GNN

The following command trains a GNN on the A3A single-dose screening dataset.

```bash
python -m gnn.train.train_primary_screening \
    --data-path split_data/AID504724-493011/SD \
    --primary-screen-label SD \
    --node-latent-dim 50 \
    --graph-latent-dim 256 \
    --out-dir checkpoints \
    --smiles-column neut-smiles \
    --max-atomic-number 53 \
    --max-num-atoms-in-mol 124 \
    --readout set_transformer \
    --id-column CID \
    --monitor-loss-name val_total_loss \
    --use-vgae \
    --num-layers 3 \
    --conv GCN \
    --use-batch-norm \
    --num-epochs 10 \
    --gnn-intermediate-dim 256 \
    --use-cuda \
    --logging-name A3A_SD \
    --batch-size 256 \
    --dataloader-num-workers 12 \
    --set-transformer-hidden-dim 1024 \
    --set-transformer-num-heads 16 \
    --set-transformer-num-sabs 2 \
    --set-transformer-dropout 0.2 \
    --epochs_per_checkpoint 1
```

This example uses a graph convolutional network (GCN) with a variational graph autoencoder (VGAE) component and a Set Transformer readout.

The trained model checkpoints are saved to the `checkpoints/` directory.

### 4. Generate predictions

After training, use `predict.py` to generate predictions for the validation dataset.

```bash
python predict.py \
    --input-csv split_data/AID504724-493011/SD/validate.csv \
    --train-csv split_data/AID504724-493011/SD/train.csv \
    --output-csv predictions/AID504724-493011/SD/validate_predictions.csv \
    --ckpt-path "checkpoints/regression-VGAE-GCN-['SD']-num_layers=3-batch_norm=True-epoch=002-val_total_loss=1.73456.ckpt"
```

The checkpoint filename above corresponds to the example training configuration. If you change the training parameters or run configuration, use the checkpoint filename generated by your own training run.

Predictions are written to the specified output CSV file.

## Repository structure

```text
hts-gnn/
├── gnn/
│   ├── src/
│   │   ├── chemprop_featurisation.py
│   │   ├── data_loading.py
│   │   ├── graph_models.py
│   │   ├── reporting.py
│   │   ├── set_transformer_models.py
│   │   └── set_transformer_modules.py
│   └── train/
│       ├── train_primary_screening.py
│       └── train_fine_tune_confirmatory_screening.py
├── predictions/
├── retrieved_data/
├── split_data/
├── data_splitting.py
├── environment.yml
├── predict.py
├── pubchem_retrieve.py
└── README.md
```

Model checkpoints are not included in the repository.


## Trained Model

A trained APOBEC3A GNN checkpoint is publicly available on Hugging Face:

**[APOBEC3A HTS GNN – Hugging Face](https://huggingface.co/jlmartin3/apobec3a-hts-gnn)**

The repository includes the trained PyTorch Lightning checkpoint (`model.ckpt`) and a model card describing the architecture, training data, and intended use.

The checkpoint can be used with the inference pipeline provided in this repository. See [`predict.py`](predict.py) for usage instructions.


## Reference hardware and software

The environment and example workflow were tested on the following system:

| Component | Configuration |
|---|---|
| Operating system | Ubuntu 26.04.1 LTS |
| Processor | Intel Xeon W-2135 |
| CPU cores / threads | 6 cores / 12 threads |
| Memory | 64 GB RAM |
| GPU | NVIDIA GeForce RTX 3070 |
| GPU memory | 8 GB |
| CUDA build | 13.0 |
| PyTorch | 2.12.1+cu130 |
| PyTorch Geometric | 2.8.0 |
| RDKit | 2024.03.6 |

The commands above use CUDA acceleration. Users with different hardware may need to adjust GPU settings, batch size, and data-loader worker count.

## Acknowledgments and references

This repository builds on the work of David Buterez and collaborators, particularly their research on multi-fidelity learning for molecular property prediction and their associated open-source implementations.

The following repositories and publications provide the methodological and software foundations for this project:

**Software repositories**

- Buterez, D. et al. [`mf-pcba`](https://github.com/davidbuterez/mf-pcba). Source code accompanying the MF-PCBA multi-fidelity HTS benchmark.
- Buterez, D. et al. [`multi-fidelity-gnns-for-drug-discovery-and-quantum-mechanics`](https://github.com/davidbuterez/multi-fidelity-gnns-for-drug-discovery-and-quantum-mechanics). Source code accompanying the multi-fidelity GNN transfer-learning work.

**Publications**

1. Buterez, D., Janet, J. P., Kiddle, S. J., & Liò, P. (2023). *MF-PCBA: Multifidelity High-Throughput Screening Benchmarks for Drug Discovery and Machine Learning*. Journal of Chemical Information and Modeling, 63(9), 2667–2678. https://doi.org/10.1021/acs.jcim.2c01569

2. Buterez, D., Janet, J. P., Kiddle, S. J., Oglic, D., & Liò, P. (2024). *Transfer learning with graph neural networks for improved molecular property prediction in the multi-fidelity setting*. Nature Communications, 15, 1517. https://doi.org/10.1038/s41467-024-45566-8

Please cite the relevant publications when using methods, datasets, or implementations derived from this work.

**APOBEC3A background**

DeWeerd, R. A. et al. (2022). *Prospectively defined patterns of APOBEC3A mutagenesis are prevalent in human cancers*. Cell Reports, 38(12), 110555. https://doi.org/10.1016/j.celrep.2022.110555

**Data source**

PubChem BioAssay, National Center for Biotechnology Information (NCBI). AID 493011 and AID 504724.

---

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.
