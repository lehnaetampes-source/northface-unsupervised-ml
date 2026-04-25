import time
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="The North Face — AI Engine",
    layout="wide",
    page_icon="🏔️"
)

# ════════════════════════════════════════════════════════════════
# 🎨 STYLE
# ════════════════════════════════════════════════════════════════
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #1a0000, #050505 60%);
    color: white;
    overflow-x: hidden;
}
body::before {
    content: "";
    position: fixed;
    width: 200%;
    height: 200%;
    background-image: radial-gradient(rgba(225,6,0,0.15) 1px, transparent 1px);
    background-size: 50px 50px;
    animation: moveBg 40s linear infinite;
    z-index: -1;
}
@keyframes moveBg {
    from { transform: translate(0,0); }
    to   { transform: translate(-500px,-500px); }
}
h1 { color: #E10600; text-shadow: 0 0 20px rgba(225,6,0,0.9); font-size: 44px; }
h2, h3 { color: #ff4d4d; }
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(225,6,0,0.6);
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 0 25px rgba(225,6,0,0.6);
    transition: 0.3s;
}
[data-testid="metric-container"]:hover {
    transform: scale(1.05);
    box-shadow: 0 0 40px rgba(225,6,0,0.9);
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d0d, #1a0000);
    border-right: 2px solid #E10600;
}
.stButton>button {
    background-color: #E10600;
    border-radius: 10px;
    border: none;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #ff1a1a;
    box-shadow: 0 0 20px rgba(225,6,0,0.9);
    transform: translateY(-2px);
}
.stDataFrame { background: rgba(255,255,255,0.03); backdrop-filter: blur(8px); }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# 📂 CHARGEMENT — cache en premier, AVANT tout st.spinner
# FIX BUG 1 : spinner uniquement après le chargement des caches
#             pour ne pas bloquer @st.cache_data et @st.cache_resource
# ════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df     = pd.read_csv("df_results.csv")
    X_umap = np.load("X_umap.npy")
    return df, X_umap

@st.cache_resource
def load_models():
    # FIX : on charge X comme scipy sparse array, pas comme dense
    X = joblib.load("X_tfidf.joblib")
    return X

# Chargement effectif (cache activé dès le premier appel)
df, X_umap = load_data()
X          = load_models()

# Animation loader APRÈS le chargement (UI uniquement)
if "loaded" not in st.session_state:
    with st.spinner("⚡ Initializing AI Engine..."):
        time.sleep(0.8)
    st.session_state.loaded = True

# ════════════════════════════════════════════════════════════════
# 🏔 HEADER
# ════════════════════════════════════════════════════════════════
col_logo, col_title = st.columns([1, 4])
with col_logo:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e5/"
        "The_North_Face_logo.svg/512px-The_North_Face_logo.svg.png",
        width=120
    )
with col_title:
    st.markdown("# THE NORTH FACE — AI ENGINE")
    st.markdown("### Unsupervised Intelligence  •  DBSCAN  •  LSA  •  Recommender")

st.markdown("---")

# ════════════════════════════════════════════════════════════════
# 📊 KPI
# ════════════════════════════════════════════════════════════════
labels        = df["cluster"].values
n             = len(labels)
n_out         = int((labels == -1).sum())
cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
out_rate      = n_out / n

c1, c2, c3 = st.columns(3)
c1.metric("Products",     n)
c2.metric("Clusters",     cluster_count)
c3.metric("Outlier Rate", f"{out_rate:.1%}")

# FIX BUG 2 : X sparse → indexer avec np.array d'entiers, pas un masque booléen
mask      = df["cluster"] != -1
mask_idx  = np.where(mask.values)[0]
y_in      = df.loc[mask, "cluster"].values

if len(mask_idx) > 10 and len(set(y_in)) > 1:
    sil = silhouette_score(X[mask_idx], y_in, metric="cosine")
    st.success(f"✅ Silhouette (cosine, sans outliers) : **{sil:.3f}**")

st.markdown("---")

# ════════════════════════════════════════════════════════════════
# 🌌 UMAP VISUALIZATION
# ════════════════════════════════════════════════════════════════
st.subheader("UMAP Projection")

color_mode = st.sidebar.radio("Color by", ["cluster", "dominant_topic"])

# FIX BUG 4 : cluster et dominant_topic sont catégoriels →
#             passer color en string pour utiliser color_discrete_map
#             et non color_continuous_scale (qui est pour valeurs continues)
if color_mode == "dominant_topic":
    color_vals = df["dominant_topic"].str.replace("topic_", "", regex=False)
else:
    color_vals = df["cluster"].astype(str)

plot_df = pd.DataFrame({
    "x":           X_umap[:, 0],
    "y":           X_umap[:, 1],
    "color":       color_vals,
    "id":          df["id"],
    "description": df["description"].str[:80] + "...",
})

fig = px.scatter(
    plot_df,
    x="x", y="y",
    color="color",          # string → discret → bonne légende par catégorie
    hover_data=["id", "description"],
    template="plotly_dark",
    color_discrete_sequence=px.colors.qualitative.Bold,   # palette qualitative
)
fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="#111")))
fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="white",
    legend_title_text=color_mode,
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ════════════════════════════════════════════════════════════════
# 🤖 RECOMMENDER
# ════════════════════════════════════════════════════════════════
st.subheader("🛒 Smart Recommender Engine")

item_id = st.selectbox("Select Product ID", df["id"].tolist())

def recommend(item_id: int, top_k: int = 5) -> pd.DataFrame:
    """
    Retourne top_k produits similaires au produit item_id.
    - Intra-cluster si produit non-outlier (plus rapide et plus pertinent)
    - Global si outlier (cluster == -1)

    FIX BUG 3 : pool est un Index pandas.
    pool[o] retourne la valeur, pas la position locale.
    On travaille donc avec des positions locales (enumerate) pour
    éviter la confusion index local vs index global du DataFrame.
    """
    row        = df[df["id"] == item_id]
    if len(row) == 0:
        st.error(f"Produit id={item_id} introuvable.")
        return pd.DataFrame()

    idx        = row.index[0]
    cluster_id = df.loc[idx, "cluster"]

    if cluster_id == -1:
        # Outlier → recherche sur tout le corpus
        sims     = cosine_similarity(X[idx], X).flatten()
        rec_pos  = sims.argsort()[::-1][1:top_k + 1]   # positions globales
        rec_sims = sims[rec_pos]
        rec_idx  = df.index[rec_pos]
    else:
        # Intra-cluster : pool = index globaux des produits du même cluster
        pool        = df.index[df["cluster"] == cluster_id].tolist()
        pool_vecs   = X[pool]                             # sous-matrice sparse
        sims        = cosine_similarity(X[idx], pool_vecs).flatten()

        # FIX : on itère sur les positions LOCALES (0..len(pool)-1)
        # et on retrouve l'index global via pool[pos]
        sorted_pos  = sims.argsort()[::-1]
        kept_pos    = [p for p in sorted_pos if pool[p] != idx][:top_k]

        rec_idx     = [pool[p] for p in kept_pos]
        rec_sims    = sims[kept_pos]

    out = df.loc[rec_idx, ["id", "description", "cluster", "dominant_topic"]].copy()
    out["similarity"] = np.round(rec_sims, 4)
    return out.sort_values("similarity", ascending=False).reset_index(drop=True)


rec = recommend(item_id)
if not rec.empty:
    # Affichage produit de référence
    ref_row = df[df["id"] == item_id].iloc[0]
    st.markdown(f"**Produit sélectionné** — ID `{item_id}` | Cluster `{ref_row['cluster']}` | {ref_row['dominant_topic']}")
    st.caption(ref_row["description"][:200])
    st.markdown("**🛍️ Recommandations :**")
    st.dataframe(rec, use_container_width=True)

st.markdown("---")

# ════════════════════════════════════════════════════════════════
# 📈 HEATMAP CLUSTERS × TOPICS
# ════════════════════════════════════════════════════════════════
st.subheader("Cluster vs Topic Overview")

ct = pd.crosstab(df["cluster"], df["dominant_topic"])
ct = ct[ct.index != -1]    # exclure outliers

fig2 = px.imshow(
    ct,
    template="plotly_dark",
    color_continuous_scale=[[0, "#1a0000"], [0.5, "#800000"], [1, "#ff0000"]],
    aspect="auto",
    text_auto=True,
)
fig2.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="white",
)
st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.markdown("### 🧠 AI System Status : **OPERATIONAL**")
