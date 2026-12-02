# Sylphy Tutorials

A practical introduction to **sequence representation and representation-space exploration with [Sylphy](https://github.com/kren-ai-lab/sylphy)**.

This tutorial collection shows how protein and peptide sequences can be transformed into numerical representations using both classical encoders and pretrained protein language models, and how those representations can then be explored through dimensionality reduction.

The notebooks are designed around a shared antibacterial peptide (**ABP**) dataset so that the representation changes while the biological observations remain the same.

> These tutorials focus on **representation generation and exploration**. They do not attempt to identify a universally best representation, benchmark predictive models, or infer biological significance from visualization alone.

---

## Overview

Sylphy is used here for three complementary tasks:

```text
protein / peptide sequences
          │
          ├── classical sequence encoders
          │
          ├── protein language model embeddings
          │
          └── dimensionality reduction
                    │
                    ▼
          numerical representation spaces
```

The tutorial series progressively moves from simple sequence encodings to pretrained protein language model embeddings and finally to low-dimensional exploration of the resulting feature spaces.

| # | Notebook | Main question | Main topics |
|---|---|---|---|
| **01** | [`01_sequence_encoders.ipynb`](01_sequence_encoders.ipynb) | How can the same sequence be represented numerically in different ways? | One-hot, ordinal, residue frequency, k-mer TF-IDF, physicochemical encoding, FFT |
| **02** | [`02_protein_language_model_embeddings.ipynb`](02_protein_language_model_embeddings.ipynb) | How do we generate configurable sequence-level embeddings from pretrained protein language models? | ESM2-T6, PLM families, device and precision, pooling, hidden layers, layer aggregation |
| **03** | [`03_reduction_and_visualization.ipynb`](03_reduction_and_visualization.ipynb) | How do different representations look when projected into lower-dimensional spaces? | Frequency, physicochemical, ESM2-T6, preprocessing, PCA, UMAP, t-SNE |

The notebooks are intended to be followed in order, although each one is written to be reasonably self-contained.

---

# Learning path

```text
01 — Classical sequence encoders
│
│   sequence
│      ↓
│   one-hot
│   ordinal
│   frequency
│   k-mer TF-IDF
│   physicochemical
│   physicochemical → FFT
│
▼
02 — Protein language model embeddings
│
│   sequence
│      ↓
│   pretrained PLM
│      ↓
│   hidden-layer selection
│      ↓
│   layer aggregation
│      ↓
│   token pooling
│      ↓
│   sequence-level embedding
│
▼
03 — Dimensionality reduction and visualization
    │
    ├── frequency
    ├── physicochemical
    └── ESM2-T6
             ↓
       preprocessing
             ↓
        PCA / UMAP / t-SNE
             ↓
      exploratory projections
```

The central idea throughout the series is that a biological sequence does not have a single numerical representation. Different encoders preserve different aspects of the original sequence and therefore create different numerical geometries.

---

# Shared tutorial dataset

All three notebooks use the same demonstration dataset:

```text
data/
└── demo_ABP/
    └── abp_sequences.csv
```

The examples focus on **antibacterial peptide sequences**.

The `sequence` column is the only field required by Sylphy for the representation workflows shown here. Additional information such as IDs, labels, sources, or other metadata can remain in the original dataset.

Before representation generation, the tutorials:

- normalize sequence case and whitespace;
- explicitly validate the input;
- require the 20 canonical amino acids;
- stop when invalid sequences are detected rather than silently removing them.

The canonical alphabet used in the tutorials is:

```text
A C D E F G H I K L M N P Q R S T V W Y
```

Labels, when available, are treated as **metadata**. They are not used to construct classical encodings, PLM embeddings, PCA, UMAP, or t-SNE coordinates.

---

# Tutorial 01 — Classical sequence encoders

[`01_sequence_encoders.ipynb`](01_sequence_encoders.ipynb) introduces the classical sequence-representation interfaces available through Sylphy.

The notebook uses the public `create_encoder(...)` interface to transform the same ABP sequences into several distinct feature spaces.

## Representations covered

### One-hot encoding

Each amino-acid identity is represented through a binary channel at each sequence position.

For a sequence representation padded to length `L` using the canonical 20-amino-acid alphabet:

```text
feature count ≈ 20 × L
```

One-hot encoding preserves both:

- residue identity;
- sequence position.

Its main practical cost is dimensionality.

---

### Ordinal encoding

Each amino acid is mapped to an integer category code while residue order is preserved.

For padded length `L`:

```text
feature count = L
```

The tutorial explicitly emphasizes that these integer values are **categorical codes**, not biochemical distances.

---

### Residue-frequency encoding

Each peptide is represented by the normalized frequency of the canonical amino acids.

```text
sequence
   ↓
amino-acid composition
   ↓
20 numerical features
```

This representation is compact and independent of peptide length, but it removes positional information.

Two peptides with the same amino-acid composition can therefore share the same frequency representation even when their residue order differs.

---

### k-mer TF-IDF

Sequences are decomposed into overlapping subsequences of length `k`.

For example:

```text
ABCDE
↓
ABC
BCD
CDE
```

The observed k-mer vocabulary defines the feature space.

This means that the representation depends on:

- the value of `k`;
- the sequences used to fit the encoder.

The notebook also inspects how changing `k` affects the size of the resulting feature space.

---

### Physicochemical encoding

Residues are mapped to numerical biochemical properties while retaining their positions along the sequence.

The tutorial uses the AAIndex property:

```text
ANDN920101
```

as a reproducible example.

Unlike ordinal encoding, the resulting values are associated with a residue property rather than arbitrary category indices.

---

### FFT representation

FFT is applied **after** a numerical sequence representation has already been generated.

The workflow demonstrated is:

```text
sequence
    ↓
physicochemical representation
    ↓
numerical signal along sequence
    ↓
FFT
    ↓
frequency-domain representation
```

FFT is therefore not treated as a direct amino-acid-string encoder.

---

## Main lesson

The notebook does not rank the encoders.

Instead, it makes their information content explicit:

| Representation | Positional information | Feature-space definition | Main characteristic |
|---|---:|---|---|
| One-hot | Yes | alphabet × padded length | sparse binary positional representation |
| Ordinal | Yes | padded length | compact categorical coding |
| Frequency | No | amino-acid alphabet | global sequence composition |
| k-mer TF-IDF | Local | observed k-mer vocabulary | local sequence-pattern representation |
| Physicochemical | Yes | padded numerical residue signal | biochemical-property representation |
| FFT | Derived | numerical input width | frequency-domain transformation |

---

# Tutorial 02 — Protein language model embeddings

[`02_protein_language_model_embeddings.ipynb`](02_protein_language_model_embeddings.ipynb) introduces Sylphy's pretrained protein language model workflow.

The main example uses:

```text
facebook/esm2_t6_8M_UR50D
```

because it is compact enough to demonstrate the full embedding workflow without requiring a large accelerator.

The main representation pipeline is:

```text
sequence
   ↓
tokenization
   ↓
protein language model
   ↓
selected hidden layer(s)
   ↓
layer aggregation
   ↓
token pooling
   ↓
one fixed-length vector per sequence
```

---

## PLM families introduced

The notebook discusses the Sylphy interface for several protein language model families, including examples from:

- **ESM2**
- **ProtT5**
- **ProtBERT**
- **Ankh2**
- **Mistral-Prot**
- **ESM-C**

Large models are intentionally not executed merely to demonstrate that the backend exists.

The tutorial instead focuses on understanding the representation contract so the same workflow can later be adapted to another compatible checkpoint.

---

## Pooling strategies

A protein language model produces token-level hidden states.

Sylphy can summarize those token representations into one sequence-level vector using:

| Pooling | Meaning |
|---|---|
| `mean` | mean across attended token representations |
| `cls` | first token representation |
| `eos` | last attended token representation |

The tutorial demonstrates that changing pooling can change the resulting vector even when dimensionality remains constant.

No pooling strategy is presented as intrinsically superior.

---

## Hidden-layer selection

The tutorial also explores different hidden-state selections, including:

```python
layers="last"
layers="last4"
layers=0
layers=1
layers=[...]
layers="all"
```

When several layers are selected, they can be combined through:

```python
layer_agg="mean"
layer_agg="sum"
layer_agg="concat"
```

`mean` and `sum` preserve the hidden dimension.

`concat` increases the representation dimensionality because the selected hidden states are concatenated.

---

## Execution settings

The notebook makes several computational choices explicit:

- CPU versus CUDA;
- FP32, FP16, or BF16 precision;
- batch size;
- maximum token length;
- CUDA out-of-memory backoff;
- pooling method;
- hidden-layer selection;
- layer aggregation.

A reproducible PLM representation should therefore be described with more detail than simply:

```text
ESM2 embeddings
```

At minimum, the representation configuration should record:

```text
model
device / precision
maximum length
selected layers
layer aggregation
pooling
```

---

# Tutorial 03 — Dimensionality reduction and visualization

[`03_reduction_and_visualization.ipynb`](03_reduction_and_visualization.ipynb) connects the previous representation workflows to Sylphy's dimensionality-reduction interface.

Three complementary representations are regenerated inside the notebook:

```text
Frequency
Physicochemical
ESM2-T6
```

The notebook is self-contained and does not require variables produced by Tutorials 01 or 02.

---

## Reduction methods

The tutorial focuses on three methods:

| Method | Type | Main role in the tutorial |
|---|---|---|
| **PCA** | Linear | dominant linear variation and explained variance |
| **UMAP** | Non-linear | neighborhood and manifold-oriented exploration |
| **t-SNE** | Non-linear | local neighborhood visualization |

Sylphy exposes dimensionality reduction through:

```python
reduce_dimensionality(...)
```

The tutorial inspects the available reducer registry rather than assuming that the three demonstrated methods are the only methods supported by the library.

---

## Preprocessing

The main comparisons use:

```python
preprocess="standardize"
```

The notebook also demonstrates that preprocessing changes the geometry supplied to the reducer.

Available preprocessing choices discussed in the tutorial include:

```text
none
standardize
normalize
robust
```

Preprocessing is treated as part of the complete projection definition rather than as an invisible implementation detail.

---

## PCA

PCA is used to:

- generate two-dimensional projections;
- inspect `explained_variance_ratio_`;
- compare how much standardized linear variance is retained in two dimensions;
- inspect cumulative explained variance across additional components.

A larger two-component explained variance is **not** interpreted as evidence that one biological representation is better.

---

## UMAP

UMAP is used for reproducible neighborhood-oriented exploration with an explicit random seed.

The tutorial discusses parameters including:

```text
n_components
n_neighbors
min_dist
metric
random_state
```

and emphasizes that the resulting layout depends on these choices.

---

## t-SNE

t-SNE is used to inspect local neighborhood organization.

The tutorial explicitly warns against interpreting:

- global map orientation;
- absolute cluster positions;
- large gaps between distant groups;
- occupied visual area;

as direct quantitative properties of the original high-dimensional space.

---

## Labels in visualization

When the ABP dataset contains a label column, labels can be used to annotate projected points.

The workflow is deliberately:

```text
numerical representation
        ↓
dimensionality reduction
        ↓
2D coordinates
        ↓
attach labels for visualization
```

not:

```text
labels
  ↓
construct representation or projection
```

This keeps representation geometry independent from the visual metadata used to interpret the figure.

---

# What the tutorials intentionally do not do

The Sylphy tutorial collection is focused on **representation**.

It does not attempt to establish:

- which representation is universally best;
- whether visible groups are statistically different;
- whether an apparent cluster corresponds to a biological population;
- whether a representation will produce better predictive performance;
- whether one PLM family is superior to another;
- whether one pooling strategy is optimal;
- whether a low-dimensional projection preserves all original geometry.

Those questions require other analytical or modeling workflows.

---

# Reproducibility principles

Several conventions are shared across the three notebooks.

### Explicit sequence validation

Invalid tutorial sequences are reported before representation generation instead of being silently removed.

### Stable biological observations

The same ABP observations are used when comparing representations.

### Labels are not representation features

Class labels remain metadata unless a later supervised workflow explicitly requires them.

### Representation configuration is part of the result

Choices such as:

```text
encoder
maximum length
k-mer size
AAIndex property
PLM checkpoint
precision
pooling
hidden layers
layer aggregation
projection preprocessing
projection parameters
random seed
```

can change the resulting numerical space and should therefore be recorded.

### Visualization is exploratory

Low-dimensional separation is not treated as proof of biological significance or predictive performance.

---

# Requirements

Use Python 3.11-3.14. From the Sylphy repository root, use `uv` to install the local package with the embedding and reduction extras, then launch Jupyter with the plotting tools:

```bash
uv sync --extra embeddings --extra reductions
uv run --with jupyterlab --with ipykernel --with matplotlib jupyter lab
```

The optional `reductions` dependencies include UMAP and may require native build tools. PyTorch 2.10 or newer is declared by the `embeddings` extra; install a CPU or CUDA build compatible with your system using the [official PyTorch selector](https://pytorch.org/get-started/locally/). A CUDA driver and a matching PyTorch CUDA build are required for GPU execution. The notebooks choose CPU with FP32 when CUDA is unavailable; CUDA uses FP16.

The ESM2-T6 examples use the `facebook/esm2_t6_8M_UR50D` checkpoint. Weights can be downloaded by Sylphy on first use and are stored in the ignored Hugging Face cache under `tutorials/.cache/` unless `HF_HOME` points elsewhere. Reuse an existing checkpoint when available. Larger PLM family examples in Tutorial 02 are explanatory and optional. Physicochemical encoding uses the bundled AAIndex property copied into Sylphy's local cache. See [Sylphy configuration](../README.md#configuration) for cache settings.

Launch Jupyter from the repository root or `tutorials/` and select a kernel that imports Sylphy 1.2.2 from this checkout. Each notebook prints the validated and imported versions, package path, and output directory in its first setup cell.

# Repository layout and data provenance

```text
tutorials/
|-- README.md
|-- 01_sequence_encoders.ipynb
|-- 02_protein_language_model_embeddings.ipynb
|-- 03_reduction_and_visualization.ipynb
|-- resources/aaindex_encoders.csv
`-- data/demo_ABP/
    |-- abp_sequences.csv
    `-- metadata.json
```

The notebooks use the same first 100 rows of `abp_sequences.csv` in source order. The original 16,556-row table is retained so that provenance and sample selection remain inspectable. `metadata.json` records the source as [UniDL4BioPep](https://github.com/dzjxzyd/UniDL4BioPep), its [2023 publication](https://academic.oup.com/bib/article/24/3/bbad135/7107929), source files, processing dates, and license. Preserve that attribution when reusing the data. Labels are only plot metadata and are never used to construct representations.

`resources/aaindex_encoders.csv` contains only the 20 canonical residue values for AAIndex `ANDN920101`, transposed from [Roxy's bundled AAIndex table](https://github.com/kren-ai-lab/roxy/blob/main/roxy/data/aaindex.csv), itself an [AAIndex](https://www.genome.jp/aaindex/) physicochemical scale. The setup cells copy this small table into Sylphy's local ignored cache if it is absent, so the demonstrated physicochemical encoder runs without a descriptor download. The original values and property code are retained.

Generated files belong in `tutorials/outputs/`; that directory, local model caches, and embedding exports are ignored by Git.

---

# Relationship to the KrenAI ecosystem

Sylphy provides numerical sequence representations that can become inputs to other parts of the KrenAI ecosystem.

Conceptually:

```text
biological sequences
        ↓
      Sylphy
        ↓
numerical representations
        │
        ├── exploratory analysis
        ├── data-centric splitting
        └── supervised modeling
```

Within the KrenAI ecosystem, these representations are reused naturally when another scientific task requires them.

Examples include:

- representation-space analysis;
- representation-aware data splitting;
- classical supervised machine learning.

The purpose of the Sylphy notebooks themselves, however, remains focused: **understand how the representations are created and how their geometry can be explored**.

---

# Suggested next steps

After completing this collection, a natural progression through the wider KrenAI tutorials is:

```text
Sylphy
  ↓
numerical sequence representations
  ↓
Ruddy
exploratory analysis of representation spaces

or

Sylphy
  ↓
BioSieve
representation-aware redundancy and splitting

or

Sylphy
  ↓
Saber
supervised machine-learning workflows
```

These are possible downstream paths, not mandatory dependencies.

---

# Sylphy

For the library source code, installation instructions, API documentation, and command-line reference, see the official Sylphy project:

**https://github.com/kren-ai-lab/sylphy**

This directory contains the Sylphy tutorial collection. See the repository README for package documentation and examples.
