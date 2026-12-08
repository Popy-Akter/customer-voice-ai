import pandas as pd
import plotly.express as px
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Customer Voice AI", page_icon="💬", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:2rem}
.hero{background:linear-gradient(110deg,#102a56,#2865a8);padding:28px;border-radius:18px;color:white}
.hero h1{color:white}.hero p{color:#e6efff}
div[data-testid="stMetric"]{background:white;padding:14px;border:1px solid #e8edf5;border-radius:12px}
</style>
""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>💬 Customer Voice AI</h1><p>Turn customer feedback into sentiment signals and business insights.</p></div>',unsafe_allow_html=True)

sample = pd.DataFrame([
("Delivery was fast and the product quality is excellent.","Delivery","Product A","2026-11-01"),
("Customer support solved my issue quickly. Very helpful team.","Support","Product B","2026-11-02"),
("The item arrived damaged and nobody replied to my complaint.","Product quality","Product A","2026-11-03"),
("Good value for money. I would definitely buy again.","Pricing","Product C","2026-11-04"),
("The app keeps crashing and checkout is frustrating.","App experience","Product B","2026-11-05"),
("I love the new design. Everything is easy to use.","User experience","Product C","2026-11-06"),
("My order was delayed by four days. Very disappointing.","Delivery","Product A","2026-11-07"),
("The price is too high for this quality.","Pricing","Product B","2026-11-08"),
("Great experience from ordering to delivery.","Delivery","Product C","2026-11-09"),
("Support was rude and did not understand my problem.","Support","Product A","2026-11-10"),
("The product works perfectly. Happy with this purchase.","Product quality","Product B","2026-11-11"),
("Easy checkout and clear instructions. Highly recommended.","App experience","Product C","2026-11-12"),
("Not worth the money. The material feels cheap.","Product quality","Product A","2026-11-13"),
("I received the wrong item, but the team replaced it.","Support","Product B","2026-11-14"),
("Excellent service and a smooth experience overall.","Support","Product C","2026-11-15"),
],columns=["review","category","product","date"])

st.sidebar.header("Dataset")
choice=st.sidebar.radio("Choose data",["Sample dataset","Upload CSV"])
if choice=="Upload CSV":
    up=st.sidebar.file_uploader("Upload customer reviews CSV",type=["csv"])
    if up is None:
        st.info("Upload a CSV or choose Sample dataset.")
        st.stop()
    try: df=pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read CSV: {e}"); st.stop()
else: df=sample.copy()

df.columns=[str(c).strip().lower().replace(" ","_") for c in df.columns]
aliases={"text":"review","feedback":"review","comment":"review","customer_review":"review","topic":"category","issue":"category","product_name":"product"}
df=df.rename(columns={c:aliases.get(c,c) for c in df.columns})
if "review" not in df.columns:
    st.error("CSV must contain a review, text, feedback, or comment column."); st.stop()
df["review"]=df["review"].fillna("").astype(str).str.strip()
df=df[df.review!=""].copy()
if df.empty:
    st.warning("No non-empty reviews found."); st.stop()
for col,default in [("category","Uncategorized"),("product","Not specified")]:
    if col not in df: df[col]=default
    df[col]=df[col].fillna(default).astype(str)

analyzer=SentimentIntensityAnalyzer()
df["sentiment_score"]=df.review.apply(lambda x: analyzer.polarity_scores(x)["compound"])
df["sentiment"]=df.sentiment_score.apply(lambda x:"Positive" if x>=.05 else ("Negative" if x<=-.05 else "Neutral"))
df["review_length"]=df.review.str.split().str.len()
if "date" in df: df["date"]=pd.to_datetime(df["date"],errors="coerce")

counts=df.sentiment.value_counts()
total=len(df); pos=int(counts.get("Positive",0)); neg=int(counts.get("Negative",0)); neu=int(counts.get("Neutral",0))
st.subheader("Feedback overview")
a,b,c,d,e=st.columns(5)
a.metric("Total reviews",f"{total:,}")
b.metric("Positive",f"{pos:,}",f"{pos/total*100:.1f}%")
c.metric("Negative",f"{neg:,}",f"{neg/total*100:.1f}%")
d.metric("Neutral",f"{neu:,}")
e.metric("Average score",f"{df.sentiment_score.mean():.2f}")

left,right=st.columns(2)
with left:
    st.markdown("#### Sentiment distribution")
    pie=df.sentiment.value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
    st.plotly_chart(px.pie(pie,names="Sentiment",values="Reviews",hole=.55),use_container_width=True)
with right:
    st.markdown("#### Feedback by category")
    bars=df.groupby(["category","sentiment"]).size().reset_index(name="Reviews")
    st.plotly_chart(px.bar(bars,x="category",y="Reviews",color="sentiment",barmode="group"),use_container_width=True)

st.divider()
st.subheader("Customer feedback explorer")
f1,f2,f3=st.columns([1,1,2])
sentiments=["Positive","Neutral","Negative"]
with f1: chosen_s=st.multiselect("Sentiment",sentiments,default=sentiments)
cats=sorted(df.category.unique().tolist())
with f2: chosen_c=st.multiselect("Category",cats,default=cats)
with f3: term=st.text_input("Search review text")
view=df[df.sentiment.isin(chosen_s)&df.category.isin(chosen_c)]
if term: view=view[view.review.str.contains(term,case=False,na=False)]
cols=["review","sentiment","sentiment_score","category","product"]
if "date" in view: cols.append("date")
st.dataframe(view[cols],use_container_width=True,hide_index=True)

st.divider()
st.subheader("Business insight suggestions")
negative=df[df.sentiment=="Negative"]
if len(negative):
    top=negative.category.value_counts()
    st.markdown(f"- Review **{top.index[0]}** first; it has the highest number of negative reviews ({top.iloc[0]}).")
else: st.markdown("- No negative reviews were detected in this sample. Check that the dataset represents a broad customer base.")
st.markdown("- Read negative reviews individually before deciding on operational changes.")
st.markdown("- Identify what customers praise in positive reviews and preserve those strengths.")
st.markdown("- Treat automated sentiment as a first-pass signal, not a substitute for human review.")

st.caption("Method: VADER sentiment lexicon for English text. Sarcasm, context, mixed-language feedback, and domain-specific wording may be misclassified. Validate important decisions manually.")
st.download_button("⬇️ Download analyzed CSV",df.to_csv(index=False).encode("utf-8"),"customer_voice_analysis.csv","text/csv")
summary=f"""CUSTOMER VOICE AI — SUMMARY
Total reviews: {total}
Positive: {pos} ({pos/total*100:.1f}%)
Neutral: {neu}
Negative: {neg} ({neg/total*100:.1f}%)
Average sentiment score: {df.sentiment_score.mean():.3f}

Automated labels are decision-support signals. Review important feedback manually.
"""
st.download_button("⬇️ Download summary",summary.encode(),"customer_voice_summary.txt","text/plain")
