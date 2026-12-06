"""Academic Success Predictor - application Streamlit.

Outil pedagogique d'aide au reperage des eleves a risque de difficulte
academique (note finale G3 < 10/20), a partir du dataset UCI Student Performance.
Le modele charge est le pipeline complet (pretraitement + regression logistique).
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODELS = BASE / "models"
PAGE_NAMES = ["Accueil", "Prédiction", "Évaluation", "Limites"]

THEMES = {
    "Clair": {
        "variables": """
        --brand: #3157d5;
        --brand-dark: #233f9e;
        --brand-contrast: #ffffff;
        --ink: #17233c;
        --text: #334155;
        --muted: #64748b;
        --surface: #ffffff;
        --canvas: #f5f7fb;
        --input: #ffffff;
        --line: #e4e9f2;
        --danger: #b42332;
        --danger-bg: #fff3f2;
        --danger-line: #f0b8b7;
        --success: #147d52;
        --success-bg: #effaf4;
        --success-line: #a9dec4;
        --warning-bg: #fff7e6;
        --warning-ink: #713f12;
        --warning-line: #f1d48a;
        --info-bg: #eff6ff;
        --info-ink: #1e40af;
        --info-line: #bfdbfe;
        --plot-bg: #ffffff;
        --plot-text: #17233c;
        --plot-cell-text: #17233c;
        """,
        "plot_bg": "#ffffff",
        "plot_text": "#17233c",
        "plot_cell_text": "#17233c",
    },
    "Sombre": {
        "variables": """
        --brand: #91aaff;
        --brand-dark: #aec0ff;
        --brand-contrast: #101722;
        --ink: #edf2fb;
        --text: #c4cede;
        --muted: #9aa8bd;
        --surface: #1c2637;
        --canvas: #101722;
        --input: #172132;
        --line: #344255;
        --danger: #ff9a9f;
        --danger-bg: #392228;
        --danger-line: #70404a;
        --success: #73d6a5;
        --success-bg: #1b342c;
        --success-line: #35654f;
        --warning-bg: #3b321e;
        --warning-ink: #f6d58a;
        --warning-line: #6b592d;
        --info-bg: #1c3048;
        --info-ink: #a9c7ff;
        --info-line: #375982;
        --plot-bg: #1c2637;
        --plot-text: #edf2fb;
        --plot-cell-text: #17233c;
        """,
        "plot_bg": "#1c2637",
        "plot_text": "#edf2fb",
        "plot_cell_text": "#17233c",
    },
}

st.set_page_config(page_title="Academic Success Predictor", page_icon="🎓", layout="wide")

with st.sidebar:
    st.markdown("## 🎓 Academic Success")
    st.caption("Prédiction de la réussite académique")
    st.toggle("Mode sombre", key="mode_sombre", value=False)
    st.divider()
    st.markdown("### Navigation")
    choix = st.radio("Page", PAGE_NAMES, label_visibility="collapsed")
    st.divider()
    st.caption("Prototype pédagogique · Données UCI")

theme = THEMES["Sombre" if st.session_state["mode_sombre"] else "Clair"]

st.markdown(
    """
    <style>
    :root {
        __THEME_VARIABLES__
    }

    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stAppViewContainer"] { background: var(--canvas); }
    .stApp,
    [data-testid="stSidebar"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stMetric"] {
        transition: background-color .2s ease, border-color .2s ease, color .2s ease;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 { color: var(--ink) !important; letter-spacing: -0.025em; }
    h1 { font-size: clamp(2rem, 3vw, 2.7rem) !important; font-weight: 750 !important; }
    h2, h3 { font-weight: 680 !important; }
    p, label, li { color: var(--text); }
    [data-testid="stHeader"] { background: var(--canvas) !important; }
    [data-testid="stHeader"] button { color: var(--ink) !important; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 18px;
        background: var(--surface);
    }
    [data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: var(--surface);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); }
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background-color: var(--input) !important;
        color: var(--ink) !important;
        border-color: var(--line) !important;
    }
    [data-baseweb="popover"],
    [role="listbox"],
    [role="option"] { background: var(--surface) !important; color: var(--ink) !important; }
    [data-testid="stNumberInput"] button,
    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
        color: var(--muted) !important;
        fill: var(--muted) !important;
    }
    [data-testid="stTabs"] button { color: var(--muted); }
    [data-testid="stTabs"] button[aria-selected="true"] { color: var(--brand); }
    [data-testid="stBaseButton-primary"] {
        min-height: 2.8rem;
        border-radius: 10px;
        background: var(--brand);
        border-color: var(--brand);
        color: var(--brand-contrast) !important;
        font-weight: 650;
    }
    [data-testid="stBaseButton-primary"]:hover {
        background: var(--brand-dark);
        border-color: var(--brand-dark);
    }
    [data-testid="stAlert"],
    [data-testid="stAlertContainer"] { border-radius: 12px; }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
        background: var(--warning-bg) !important;
        color: var(--warning-ink) !important;
        border: 1px solid var(--warning-line);
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
        background: var(--danger-bg) !important;
        color: var(--danger) !important;
        border: 1px solid var(--danger-line);
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
        background: var(--success-bg) !important;
        color: var(--success) !important;
        border: 1px solid var(--success-line);
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
        background: var(--info-bg) !important;
        color: var(--info-ink) !important;
        border: 1px solid var(--info-line);
    }
    [data-testid="stAlertContainer"]:has([data-testid^="stAlertContent"]) p,
    [data-testid="stAlertContainer"]:has([data-testid^="stAlertContent"]) strong {
        color: inherit !important;
    }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }
    .page-eyebrow {
        margin: 0 0 .35rem 0;
        color: var(--brand);
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .page-description { margin-top: -.5rem; color: var(--muted); font-size: 1.05rem; }
    .st-key-result-risk {
        border: 1px solid var(--danger-line) !important;
        border-radius: 18px !important;
        background: var(--danger-bg) !important;
        padding: 1rem !important;
    }
    .st-key-result-success {
        border: 1px solid var(--success-line) !important;
        border-radius: 18px !important;
        background: var(--success-bg) !important;
        padding: 1rem !important;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid var(--line);
        background: var(--surface);
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: var(--ink) !important; }
    </style>
    """.replace("__THEME_VARIABLES__", theme["variables"]),
    unsafe_allow_html=True,
)


@st.cache_resource
def charger_modele():
    return joblib.load(MODELS / "best_model.pkl")


def lire_csv(nom):
    p = MODELS / nom
    return pd.read_csv(p) if p.exists() else None


# Champs du formulaire : (colonne, libelle, type, options / bornes, defaut)
OUI_NON = ["no", "yes"]
CATEGORIELLES = {
    "school": ("École", ["GP", "MS"], "GP"),
    "sex": ("Sexe", ["F", "M"], "F"),
    "address": ("Adresse (U = urbaine, R = rurale)", ["U", "R"], "U"),
    "famsize": ("Taille de la famille (LE3 = ≤ 3, GT3 = > 3)", ["LE3", "GT3"], "GT3"),
    "Pstatus": ("Parents (T = ensemble, A = séparés)", ["T", "A"], "T"),
    "Mjob": ("Profession de la mère", ["at_home", "health", "other", "services", "teacher"], "other"),
    "Fjob": ("Profession du père", ["at_home", "health", "other", "services", "teacher"], "other"),
    "reason": ("Raison du choix de l'école", ["course", "home", "other", "reputation"], "course"),
    "guardian": ("Tuteur légal", ["mother", "father", "other"], "mother"),
    "schoolsup": ("Soutien scolaire de l'école", OUI_NON, "no"),
    "famsup": ("Soutien scolaire de la famille", OUI_NON, "yes"),
    "paid": ("Cours particuliers payants (maths)", OUI_NON, "no"),
    "activities": ("Activités extrascolaires", OUI_NON, "yes"),
    "nursery": ("A fréquenté la maternelle", OUI_NON, "yes"),
    "higher": ("Souhaite faire des études supérieures", OUI_NON, "yes"),
    "internet": ("Accès à Internet à la maison", OUI_NON, "yes"),
    "romantic": ("En couple", OUI_NON, "no"),
}
NUMERIQUES = {
    "age": ("Âge", 15, 22, 17),
    "Medu": ("Niveau d'études de la mère (0-4)", 0, 4, 2),
    "Fedu": ("Niveau d'études du père (0-4)", 0, 4, 2),
    "traveltime": ("Temps de trajet (1 = <15 min … 4 = >1 h)", 1, 4, 1),
    "studytime": ("Temps d'étude hebdo (1 = <2 h … 4 = >10 h)", 1, 4, 2),
    "failures": ("Échecs antérieurs (0-3)", 0, 3, 0),
    "famrel": ("Qualité des relations familiales (1-5)", 1, 5, 4),
    "freetime": ("Temps libre après l'école (1-5)", 1, 5, 3),
    "goout": ("Sorties entre amis (1-5)", 1, 5, 3),
    "Dalc": ("Alcool en semaine (1-5)", 1, 5, 1),
    "Walc": ("Alcool le week-end (1-5)", 1, 5, 2),
    "health": ("État de santé (1 = mauvais … 5 = très bon)", 1, 5, 3),
    "G1": ("Note de la période 1 (G1, /20)", 0, 20, 10),
    "G2": ("Note de la période 2 (G2, /20)", 0, 20, 10),
}

PRUDENCE = (
    "⚠️ **Outil pédagogique d'aide au repérage.** Cette estimation repose sur un petit jeu de "
    "données d'élèves du secondaire portugais. Elle **ne remplace pas l'appréciation d'un "
    "enseignant** et ne doit jamais servir à sanctionner ou pénaliser un élève."
)


def render_page_header(titre, description, rubrique):
    st.markdown(
        f'<p class="page-eyebrow">{rubrique}</p><h1>{titre}</h1>'
        f'<p class="page-description">{description}</p>',
        unsafe_allow_html=True,
    )
    st.warning(PRUDENCE, icon="⚠️")


def valider(donnees, colonnes_attendues):
    """Controle des champs requis et des bornes. Retourne la liste des erreurs."""
    erreurs = []
    for c in colonnes_attendues:
        if c not in donnees or donnees[c] in (None, ""):
            erreurs.append(f"Champ manquant : {c}")
    for c, (_, lo, hi, _) in NUMERIQUES.items():
        v = donnees.get(c)
        if v is not None and not (lo <= v <= hi):
            erreurs.append(f"{c} doit être compris entre {lo} et {hi}.")
    for c, (_, opts, _) in CATEGORIELLES.items():
        if donnees.get(c) not in opts:
            erreurs.append(f"{c} : valeur invalide.")
    return erreurs


def afficher_champ(colonne, conteneur):
    if colonne in NUMERIQUES:
        libelle, minimum, maximum, defaut = NUMERIQUES[colonne]
        return conteneur.number_input(
            libelle, minimum, maximum, defaut, step=1, key=f"input_{colonne}"
        )
    if colonne in CATEGORIELLES:
        libelle, options, defaut = CATEGORIELLES[colonne]
        return conteneur.selectbox(
            libelle, options, index=options.index(defaut), key=f"input_{colonne}"
        )
    raise KeyError(f"Champ de formulaire non défini : {colonne}")


# ----------------------------------------------------------------- pages
def page_accueil():
    render_page_header(
        "Academic Success Predictor",
        "Un outil pédagogique pour explorer le repérage précoce des difficultés scolaires.",
        "Projet de data science · UCI Student Performance",
    )
    with st.container(border=True):
        st.subheader("Anticiper pour mieux accompagner")
        st.markdown(
            """
            Peut-on repérer suffisamment tôt les élèves qui risquent une difficulté
            académique, afin de leur proposer un accompagnement ?

            - **Cible :** difficulté académique = note finale `G3 < 10/20` (classe 1).
            - **Moment de la prédiction :** fin de la 2ᵉ période (`G1` et `G2` connues, `G3` inconnue).
            - **Données :** *Student Performance* (UCI), cours de mathématiques, 395 élèves du secondaire.
            - **Modèle :** régression logistique dans un pipeline scikit-learn.
            - **Variables exclues :** `G3` (fuite de données) et `absences` (cumulée sur l'année).
            """
        )
    st.write("")
    indicateurs = st.columns(3)
    indicateurs[0].metric("Élèves dans le jeu de données", "395")
    indicateurs[1].metric("Variables du modèle", "31")
    indicateurs[2].metric("Seuil de difficulté", "G3 < 10/20")
    st.caption("Utilisez la navigation à gauche pour tester un profil ou consulter l'évaluation.")


def page_prediction():
    render_page_header(
        "Estimer un profil",
        "Saisissez les informations connues à la fin de la deuxième période.",
        "Prédiction",
    )
    modele = charger_modele()
    colonnes = list(modele.feature_names_in_)
    if len(colonnes) != 31:
        st.error(f"Le pipeline doit attendre 31 variables, mais en attend {len(colonnes)}.")
        return

    groupes = {
        "Profil et famille": [
            "school", "sex", "age", "address", "famsize", "Pstatus",
            "Medu", "Fedu", "Mjob", "Fjob", "guardian",
        ],
        "Parcours et accompagnement": [
            "reason", "traveltime", "studytime", "failures", "schoolsup",
            "famsup", "paid", "activities", "nursery", "higher",
        ],
        "Habitudes et bien-être": [
            "internet", "romantic", "famrel", "freetime", "goout",
            "Dalc", "Walc", "health",
        ],
    }

    with st.form("formulaire_prediction"):
        with st.container(border=True):
            st.subheader("Les notes intermédiaires")
            st.caption("G1 et G2 sont les deux notes les plus déterminantes pour le modèle.")
            c1, c2 = st.columns(2)
            donnees = {}
            for colonne, conteneur in zip(("G1", "G2"), (c1, c2)):
                donnees[colonne] = afficher_champ(colonne, conteneur)

        st.subheader("Profil scolaire et personnel")
        st.caption("Complétez les informations complémentaires dans les sections ci-dessous.")
        onglets = st.tabs(list(groupes))
        for onglet, champs in zip(onglets, groupes.values()):
            with onglet:
                colonnes_champs = st.columns(3)
                for index, colonne in enumerate(champs):
                    donnees[colonne] = afficher_champ(
                        colonne, colonnes_champs[index % len(colonnes_champs)]
                    )

        soumis = st.form_submit_button(
            "Lancer l'estimation", type="primary", use_container_width=True
        )

    if soumis:
        if set(donnees) != set(colonnes):
            manquantes = sorted(set(colonnes) - set(donnees))
            supplementaires = sorted(set(donnees) - set(colonnes))
            st.error(
                "Les champs du formulaire ne correspondent pas au schéma du modèle. "
                f"Manquants : {manquantes or 'aucun'} ; supplémentaires : "
                f"{supplementaires or 'aucun'}."
            )
            return
        erreurs = valider(donnees, colonnes)
        if erreurs:
            for erreur in erreurs:
                st.error(erreur)
            return

        # Réordonne les entrées exactement comme feature_names_in_ avant l'inférence.
        X = pd.DataFrame([{colonne: donnees[colonne] for colonne in colonnes}])
        classes = list(modele.classes_)
        if 1 not in classes:
            st.error("Le pipeline ne fournit pas la classe de difficulté (1).")
            return
        proba = float(modele.predict_proba(X)[0, classes.index(1)])
        classe = int(modele.predict(X)[0])

        st.write("")
        st.subheader("Résultat de l'estimation")
        cle_resultat = "result-risk" if classe == 1 else "result-success"
        with st.container(border=True, key=cle_resultat):
            mesures = st.columns(2)
            mesures[0].metric(
                "Classe estimée",
                "Risque détecté" if classe == 1 else "Pas de difficulté estimée",
            )
            mesures[1].metric("Probabilité de difficulté", f"{proba:.1%}")
            st.progress(proba, text="Probabilité estimée de difficulté académique")

            if classe == 1:
                st.error(
                    "🔴 **Risque de difficulté académique détecté.** "
                    "Cette estimation peut inviter à proposer un échange ou un accompagnement."
                )
            else:
                st.success(
                    "🟢 **Pas de difficulté académique estimée.** "
                    "Ce résultat ne garantit pas la réussite et ne remplace pas le suivi pédagogique."
                )

        if 0.25 <= proba <= 0.75:
            st.info(
                "La probabilité est proche de la zone d'incertitude : interprétez avec une "
                "grande prudence et privilégiez l'avis d'un enseignant."
            )
        st.caption("Seuil de décision : 50 %. Le modèle dépend fortement de G1 et G2.")


def page_evaluation():
    render_page_header(
        "Évaluation des modèles",
        "Consultez les performances et les erreurs observées sur les données de test.",
        "Transparence du modèle",
    )
    res = lire_csv("resultats_modeles.csv")
    cv = lire_csv("resultats_cv.csv")
    mats = None
    p = MODELS / "matrices_confusion.json"
    if p.exists():
        mats = json.loads(p.read_text(encoding="utf-8"))

    if res is None and cv is None and mats is None:
        st.info(
            "Fichiers d'évaluation introuvables. Placez `resultats_modeles.csv`, "
            "`resultats_cv.csv` et `matrices_confusion.json` (générés par le notebook, "
            "cellule 37) dans le dossier `models/`."
        )
        return

    if res is not None:
        with st.container(border=True):
            st.subheader("Comparaison sur le jeu de test (79 élèves)")
            st.dataframe(
                res.style.format(
                    {c: "{:.3f}" for c in res.columns if res[c].dtype.kind == "f"}
                ),
                use_container_width=True,
            )
            st.caption(
                "Les faux négatifs (élèves en difficulté non repérés) sont l'erreur la plus coûteuse."
            )
    if cv is not None:
        with st.container(border=True):
            st.subheader("Validation croisée stratifiée")
            st.caption("5 plis sur le jeu d'entraînement")
            st.dataframe(
                cv.style.format(
                    {c: "{:.3f}" for c in cv.columns if cv[c].dtype.kind == "f"}
                ),
                use_container_width=True,
            )
    if mats:
        st.subheader("Matrices de confusion · jeu de test")
        etiq = ["Sans difficulté (0)", "En difficulté (1)"]
        cartes = st.columns(2)
        for index, (nom, matrice) in enumerate(mats.items()):
            with cartes[index % 2]:
                with st.container(border=True):
                    cm = np.array(matrice)
                    fig, ax = plt.subplots(
                        figsize=(4, 3.4),
                        facecolor=theme["plot_bg"],
                    )
                    ax.set_facecolor(theme["plot_bg"])
                    ax.imshow(cm, cmap="Blues")
                    ax.set_xticks([0, 1], etiq, fontsize=7)
                    ax.set_yticks([0, 1], etiq, fontsize=7)
                    ax.set_xlabel("Prédiction", fontsize=8)
                    ax.set_ylabel("Réalité", fontsize=8)
                    ax.set_title(nom, fontsize=9)
                    ax.tick_params(colors=theme["plot_text"])
                    ax.xaxis.label.set_color(theme["plot_text"])
                    ax.yaxis.label.set_color(theme["plot_text"])
                    ax.title.set_color(theme["plot_text"])
                    for spine in ax.spines.values():
                        spine.set_color(theme["plot_text"])
                    for (i, j), valeur in np.ndenumerate(cm):
                        ax.text(
                            j, i, int(valeur), ha="center", va="center",
                            color=(
                                "white"
                                if valeur > cm.max() / 2
                                else theme["plot_cell_text"]
                            ),
                        )
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)


def page_limites():
    render_page_header(
        "Limites et biais",
        "Les résultats doivent être replacés dans leur contexte avant toute interprétation.",
        "À lire avant toute utilisation",
    )
    with st.container(border=True):
        st.markdown(
            """
            - **Petit dataset :** 395 élèves (130 en difficulté), résultats potentiellement instables.
            - **Contexte :** élèves du *secondaire*, deux écoles portugaises, un seul cours : pas de
              généralisation à l'enseignement supérieur.
            - **Dépendance aux notes passées :** sans G1/G2, la détection devient peu fiable.
            - **Variables sensibles** (sexe, école, profession des parents…) : risque de reproduire des
              inégalités ; performances par sous-groupe non mesurées.
            - **Seuil arbitraire :** `G3 < 10`.
            - **Corrélation ≠ causalité.**
            """
        )


PAGES = {
    "Accueil": page_accueil,
    "Prédiction": page_prediction,
    "Évaluation": page_evaluation,
    "Limites": page_limites,
}

PAGES[choix]()
