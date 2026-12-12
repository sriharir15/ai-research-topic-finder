# Project Report: AI Research Topic Finder (AI-PR-013)
Sri Hari, DAS014361

## Objective
Help a researcher find relevant and trending topics from paper titles and abstracts.

## Data
18 short sample records (2023-2025) in data/papers.json. They are illustrative, written for this project, not real publications.

## Method
1. Preprocess: lowercase, tokenize, remove stop words, lemmatize.
2. Keywords: highest TF-IDF unigrams and bigrams per paper.
3. Topics: Latent Dirichlet Allocation.
4. Clustering: K-Means on TF-IDF vectors.
5. Trends: number of papers mentioning a word, split by year.
6. Recommendations: cosine similarity between interests and papers.
7. Gaps: methods from a fixed list that are absent in a domain.

## Limitations
The dataset is very small, so topics, clusters and trends are only demonstrations.
Matching is word-based and does not understand synonyms.

## Future work
Load real abstracts (for example from the arXiv API) and try BERTopic.
