"""AI Research Topic Finder (Task AI-PR-013): core logic and command-line demo."""
import json
import re
from collections import Counter
from pathlib import Path

import nltk
import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = Path(__file__).parent / "data" / "papers.json"
GENERIC = {"ai", "application", "technique", "approach", "model", "using", "including", "paper"}
METHODS = ["deep learning", "reinforcement learning", "federated learning", "transfer learning",
           "generative", "explainable", "graph neural", "multimodal", "language model"]


def _load_nltk():
    """Return (stopwords, lemmatize). Falls back safely if NLTK data is unavailable."""
    for name in ("stopwords", "wordnet"):
        nltk.download(name, quiet=True)
    try:
        from nltk.corpus import stopwords
        stops = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")
        return stops, lemmatizer.lemmatize
    except LookupError:
        print("Note: NLTK data not found, using basic fallback.")
        return set(ENGLISH_STOP_WORDS), lambda w: w


class ResearchTopicFinder:
    def __init__(self, path=DATA_FILE):
        self.stop_words, self.lemmatize = _load_nltk()
        self.papers = json.loads(Path(path).read_text(encoding="utf-8"))
        for p in self.papers:
            p["clean_text"] = self.preprocess(f"{p['title']} {p['abstract']}")
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(p["clean_text"] for p in self.papers)
        terms = self.vectorizer.get_feature_names_out()
        for p, row in zip(self.papers, self.matrix.toarray()):
            p["keywords"] = [terms[i] for i in row.argsort()[::-1][:5] if row[i] > 0]

    def preprocess(self, text):
        tokens = re.findall(r"[a-z]+", text.lower())
        tokens = [self.lemmatize(t) for t in tokens if t not in self.stop_words]
        return " ".join(t for t in tokens if t not in GENERIC and len(t) > 1)

    def filter(self, domain=None):
        return [p for p in self.papers if not domain or p["domain"].lower() == domain.lower()]

    def domains(self):
        return sorted({p["domain"] for p in self.papers})

    def trending_keywords(self, domain=None, n=10):
        """Words ranked by the number of papers that mention them."""
        counts = Counter(w for p in self.filter(domain) for w in set(p["clean_text"].split()))
        return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:n]

    def yearly_trends(self, domain=None, n=8):
        """Papers per year for the top keywords."""
        papers = self.filter(domain)
        years = sorted({p["year"] for p in self.papers})
        words = [w for w, _ in self.trending_keywords(domain, n)]
        return pd.DataFrame(
            {y: [sum(p["year"] == y and w in p["clean_text"].split() for p in papers) for w in words]
             for y in years}, index=words)

    def extract_topics(self, n_topics=4, n_words=5):
        """Topic modelling with LDA."""
        cv = CountVectorizer()
        counts = cv.fit_transform(p["clean_text"] for p in self.papers)
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42).fit(counts)
        words = cv.get_feature_names_out()
        return [[words[i] for i in comp.argsort()[::-1][:n_words]] for comp in lda.components_]

    def cluster_topics(self, n_clusters=4):
        labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(self.matrix)
        clusters = {}
        for label, paper in zip(labels, self.papers):
            clusters.setdefault(int(label), []).append(paper)
        return dict(sorted(clusters.items()))

    def recommend(self, interests, n=5, domain=None):
        """Rank papers by TF-IDF cosine similarity to the user's interests."""
        query = self.vectorizer.transform([self.preprocess(interests)])
        scores = cosine_similarity(query, self.matrix)[0]
        ranked = sorted(zip(scores, self.papers), key=lambda x: -x[0])
        allowed = {p["title"] for p in self.filter(domain)}
        return [{"title": p["title"], "domain": p["domain"], "score": round(float(s), 3),
                 "keywords": p["keywords"]}
                for s, p in ranked if s > 0 and p["title"] in allowed][:n]

    def research_gaps(self, domain, n=5):
        """Methods that no paper in this domain mentions (candidate ideas, not proof of a gap)."""
        text = " | ".join(f"{p['title']} {p['abstract']}".lower() for p in self.filter(domain))
        return [f"{m.title()} in {domain}" for m in METHODS if m not in text][:n]

    def report(self, interests="", domain=None):
        lines = ["# Research Topic Report", "",
                 f"Papers analysed: {len(self.filter(domain))}",
                 f"Domain: {domain or 'All'}", "", "## Trending keywords"]
        lines += [f"- {w}: {c} papers" for w, c in self.trending_keywords(domain)]
        lines += ["", "## Topics (LDA, all papers)"]
        lines += [f"- Topic {i}: {', '.join(t)}" for i, t in enumerate(self.extract_topics(), 1)]
        if interests:
            lines += ["", f"## Recommendations for: {interests}"]
            lines += [f"- {r['title']} ({r['domain']}, score {r['score']})"
                      for r in self.recommend(interests, domain=domain)]
        if domain:
            lines += ["", "## Possible research gaps"]
            lines += [f"- {g}" for g in self.research_gaps(domain)]
        return "\n".join(lines) + "\n"


def main():
    finder = ResearchTopicFinder()
    print("Trending keywords:", finder.trending_keywords(n=5))
    print("\nTopic clusters:")
    for cid, papers in finder.cluster_topics().items():
        print(f"  Cluster {cid + 1}: " + "; ".join(p["title"] for p in papers))
    interests = input("\nEnter your research interests: ").strip() or "AI for healthcare"
    text = finder.report(interests)
    print("\n" + text)
    Path("report_output.md").write_text(text, encoding="utf-8")
    print("Saved to report_output.md")


if __name__ == "__main__":
    main()
