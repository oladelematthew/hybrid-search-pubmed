# Hybrid Search over Medical Research

A search engine for medical research abstracts that searches two ways at once, **by meaning**
and **by exact words**, then merges the two result lists into one.

Built on 100 abstracts from [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA)
with Qdrant and FastEmbed.

## How it works

```mermaid
flowchart LR
    Q([Your question]) --> D["Meaning search<br/>BGE-Large (dense)"]
    Q --> S["Exact-word search<br/>SPLADE (sparse)"]
    D --> F{{"Reciprocal Rank Fusion"}}
    S --> F
    F --> R([One ranked list])
```

## Preparing the documents

```mermaid
flowchart LR
    A[(PubMedQA<br/>211,269 records)] --> B[Take 100] --> C[Check quality]
    C --> E[Labelled context<br/>+ conclusion] --> G[Two embeddings<br/>per document] --> H[(Qdrant)]
```

The question is left out of the document text, so a search cannot match on its own wording.

## Merging the results

Each document scores `1 / (60 + rank)` in each list, and the two scores are added.
A missing document counts as rank 1000. Only positions are used, so the two searches'
very different score scales never need converting.

For *"male hormone levels measured in blood and spit"*, the testosterone study ranked first,
found by both searches. Of each search's top 10, four documents appeared in both.
Appearing in both does not guarantee relevance: a knee-surgery abstract ranked fourth.

## Results

The correct answer for each question is the abstract it came from.

**Short searches (3 longest words of each question)**

| Method | Hit@1 | Hit@3 | MRR@10 |
|---|---|---|---|
| Meaning (dense) | 0.91 | 0.97 | 0.944 |
| Exact words (sparse) | **0.97** | **1.00** | **0.985** |
| Hybrid (RRF) | 0.95 | 0.99 | 0.972 |

```mermaid
xychart-beta
    title "Right answer ranked first (%), short searches"
    x-axis ["Meaning", "Exact words", "Hybrid"]
    y-axis "Percent" 0 --> 100
    bar [91, 97, 95]
```

**Full questions:** all three methods scored 1.00 on every measure.

## What I learned

- Hybrid search did **not** beat exact-word search here. It landed between the two.
- Full questions share so much wording with their abstracts that the test cannot separate the methods.
- Medical text is full of rare, precise terms, which favours exact-word matching.
- 100 documents is a small test. A larger collection and questions written by people would say more.

## Run it

| File | What it is |
|---|---|
| [`hybrid_search.ipynb`](hybrid_search.ipynb) | The notebook, with all outputs and charts |
| [`hybrid_search.py`](hybrid_search.py) | The same code as a plain Python script |
| [`requirements.txt`](requirements.txt) | Libraries needed |

[Open the notebook in Colab](https://colab.research.google.com/github/oladelematthew/hybrid-search-pubmed/blob/main/hybrid_search.ipynb)
and choose **Runtime → Run all**, or run it locally:

```bash
pip install -r requirements.txt
python hybrid_search.py
```

Embedding the documents takes about 13 minutes on Colab's free CPU runtime.

## Credits

Assignment from the Interview Kickstart Forward Deployed Engineering program.
Solution built with help from Claude. The short-search test is an addition beyond the assignment.
