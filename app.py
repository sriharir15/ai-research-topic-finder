"""Streamlit dashboard. Run: streamlit run app.py"""
import streamlit as st

from topic_finder import ResearchTopicFinder

st.set_page_config(page_title="AI Research Topic Finder", layout="wide")


@st.cache_resource
def load():
    return ResearchTopicFinder()


finder = load()
st.title("AI Research Topic Finder")
choice = st.sidebar.selectbox("Domain", ["All"] + finder.domains())
domain = None if choice == "All" else choice
interests = st.text_input("Your research interests", "AI for healthcare and medical diagnosis")

rec, trend, cluster, gap = st.tabs(["Recommendations", "Trends", "Topics and clusters", "Research gaps"])
with rec:
    results = finder.recommend(interests, domain=domain)
    if results:
        st.dataframe(results)
    else:
        st.info("No matches. Try other words or choose All domains.")
with trend:
    st.subheader("Papers mentioning each keyword")
    st.bar_chart(dict(keyword=[w for w, _ in finder.trending_keywords(domain)],
                      papers=[c for _, c in finder.trending_keywords(domain)]), x="keyword", y="papers")
    st.subheader("Keyword counts by year")
    st.dataframe(finder.yearly_trends(domain))
with cluster:
    for i, words in enumerate(finder.extract_topics(), 1):
        st.write(f"**Topic {i}:** {', '.join(words)}")
    k = st.slider("Number of clusters", 2, 6, 4)
    for cid, papers in finder.cluster_topics(k).items():
        with st.expander(f"Cluster {cid + 1} ({len(papers)} papers)"):
            for p in papers:
                st.write(f"{p['title']} ({p['domain']})")
with gap:
    if domain:
        st.caption("Ideas not covered in this small dataset. Check real literature before choosing one.")
        for g in finder.research_gaps(domain):
            st.write(g)
    else:
        st.info("Choose a domain in the sidebar to see gap ideas.")

st.download_button("Download report", finder.report(interests, domain), "research_report.md")
