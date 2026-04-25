# 🏔️ The North Face — AI Engine
### Unsupervised Machine Learning · NLP · Recommender System · Topic Modeling

> Projet réalisé dans le cadre de la formation **Jedha Bootcamp** (Unsupervised Machine Learning)

---

## 📋 Contexte

The North Face souhaite booster ses ventes en ligne via deux leviers ML :
- Un **système de recommandation** de produits similaires (*"Vous aimerez aussi..."*)
- Une **réorganisation automatique du catalogue** par thèmes latents pour améliorer la navigation

---

## 🎯 Objectifs

| Partie | Objectif | Méthode |
|--------|----------|---------|
| 1 | Grouper les produits par similarité de description | DBSCAN + TF-IDF |
| 2 | Recommander des produits similaires à un utilisateur | Cosine similarity intra-cluster |
| 3 | Extraire les thèmes latents des descriptions | LSA (TruncatedSVD) |

---

## 🗂️ Structure du projet

```
northface-ml/
│
├── NorthFace_FINAL (1).ipynb     # Notebook principal (pipeline complet)
├── app_northface.py              # Application Streamlit interactive
│
├── sample-data.csv               # Dataset brut (500 produits TNF)
├── df_results.csv                # Dataset enrichi (cluster + dominant_topic)
│
├── tfidf_vectorizer.joblib       # Vectoriseur TF-IDF entraîné
├── X_tfidf.joblib                # Matrice TF-IDF sparse (500 × 4684)
├── lsa_svd.joblib                # Modèle LSA (TruncatedSVD, 20 topics)
├── svd50.joblib                  # SVD 50D pour projection UMAP
├── X_umap.npy                    # Coordonnées UMAP 2D
│
└── README.md
```

---

## 🔬 Pipeline ML

### 1. Preprocessing NLP (spaCy)
- Nettoyage regex (minuscules, suppression ponctuation/chiffres)
- Lemmatisation rule-based via spaCy
- Suppression des stop words
- Filtrage des tokens < 3 caractères

### 2. Vectorisation TF-IDF
```python
TfidfVectorizer(
    ngram_range=(1, 2),   # unigrammes + bigrammes
    min_df=3,             # ignore les termes trop rares
    max_df=0.85,          # ignore les termes trop fréquents
    sublinear_tf=True,    # log(tf+1) pour atténuer les répétitions
    norm='l2'             # vecteurs unitaires → cosine = dot product
)
```
→ Matrice sparse **500 × 4684**

### 3. Clustering DBSCAN
- Distance cosinus (adaptée aux vecteurs texte)
- Grid search sur `eps` → sélection `eps=0.75`, `min_samples=5`
- **12 clusters**, 6.6% d'outliers

### 4. Recommender System
- Similarité cosinus intra-cluster pour les produits assignés
- Fallback sur le corpus global pour les outliers (cluster = -1)
- Retourne les **top-5 produits les plus similaires**

### 5. Topic Modeling LSA
- TruncatedSVD avec **20 topics**
- Variance expliquée : ~29.8%
- Extraction du topic dominant par produit → variable `topic_encoded_df`

---

## 📊 Résultats

| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| Clusters DBSCAN | 12 | Dans la cible (10-20) |
| Outlier rate | 6.6% | Faible — bonne couverture |
| Silhouette (cosine) | 0.14 | Modéré — attendu sur ce corpus homogène |
| Davies-Bouldin | 1.56 | Acceptable (< 2.0) |
| Stability ARI | 0.938 ± 0.03 | Clusters très stables |
| Topics LSA | 20 | Dans la cible (10-20) |
| Variance expliquée | 29.8% | |

> **Note sur le silhouette** : Le score modéré s'explique par la nature du corpus — toutes les descriptions TNF partagent un vocabulaire outdoor commun (*jacket*, *material*, *fit*) qui rapproche naturellement les vecteurs entre clusters. L'ARI à 0.938 confirme la robustesse réelle du modèle.

---

## 🚀 Lancer l'application Streamlit

### Prérequis
```bash
pip install streamlit pandas numpy scikit-learn plotly joblib umap-learn
```

### Lancement
```bash
streamlit run app_northface.py
```

L'app propose :
- **KPI dashboard** : nombre de produits, clusters, taux d'outliers, score silhouette
- **Visualisation UMAP** interactive (colorée par cluster ou topic dominant)
- **Recommender Engine** : sélectionner un produit → obtenir 5 recommandations avec score de similarité
- **Heatmap Cluster × Topic** : croisement DBSCAN / LSA

---

## 🛠️ Stack technique

| Outil | Usage |
|-------|-------|
| `spaCy` | Preprocessing NLP (lemmatisation, stop words) |
| `scikit-learn` | TF-IDF, DBSCAN, TruncatedSVD, métriques |
| `umap-learn` | Réduction dimensionnelle 50D → 2D |
| `streamlit` | Application web interactive |
| `plotly` | Visualisations interactives |
| `joblib` | Sérialisation des modèles |

---

## 📦 Dataset

[The North Face product catalog — Kaggle](https://www.kaggle.com/cclark/product-item-data)

- 500 descriptions de produits (vêtements, équipements outdoor)
- Colonnes : `id`, `description`

---

## 👤 Auteur

Projet réalisé dans le cadre du bootcamp **Jedha — Full Stack** (Unsupervised Machine Learning)
