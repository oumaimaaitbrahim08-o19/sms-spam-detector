
import streamlit as st
import joblib

# Configuration de la page
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# Chargement du nouveau modèle
modele = joblib.load("modele_spam.pkl")

# Seuil de classification
SEUIL = 0.2

# Initialisation de l'historique
if "historique" not in st.session_state:
    st.session_state.historique = []


# Fonction pour effacer le message
def effacer_message():
    st.session_state.message = ""


# Initialisation du message
if "message" not in st.session_state:
    st.session_state.message = ""


# Style CSS
st.markdown("""
<style>
.stApp {
    background-color: #f3f6fc;
}

.titre {
    text-align: center;
    color: #243b64;
    font-size: 38px;
    font-weight: bold;
}

.description {
    text-align: center;
    color: #65748b;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)


# En-tête
st.markdown(
    '<div class="titre">📩 SMS Spam Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="description">Détection intelligente des SMS indésirables avec Naive Bayes</div>',
    unsafe_allow_html=True
)

st.divider()


# Statistiques
total = len(st.session_state.historique)

nombre_spam = sum(
    1 for item in st.session_state.historique
    if item["resultat"] == "spam"
)

nombre_ham = sum(
    1 for item in st.session_state.historique
    if item["resultat"] == "ham"
)

st.subheader("📊 Statistiques")

col1, col2, col3 = st.columns(3)

col1.metric("Total analysé", total)
col2.metric("Messages SPAM", nombre_spam)
col3.metric("Messages HAM", nombre_ham)

st.divider()


# Zone d'analyse
st.subheader("🔍 Analyser un message")

message = st.text_area(
    "Entrez votre SMS :",
    placeholder="Écrivez votre message ici...",
    height=150,
    key="message"
)


# Boutons
col_analyser, col_effacer = st.columns(2)

with col_analyser:
    analyser = st.button(
        "🔍 Analyser",
        use_container_width=True
    )

with col_effacer:
    st.button(
        "🧹 Effacer",
        use_container_width=True,
        on_click=effacer_message
    )


# Analyse du message
if analyser:

    if message.strip() == "":
        st.warning("Veuillez entrer un message.")

    else:
        # Calcul des probabilités
        probabilites = modele.predict_proba([message])[0]

        # Position de la classe SPAM
        classes = list(modele.classes_)
        indice_spam = classes.index("spam")

        # Probabilité du SPAM
        proba_spam = probabilites[indice_spam]

        # Classification avec le seuil 0.2
        if proba_spam >= SEUIL:
            prediction = "spam"
            confiance = proba_spam * 100
        else:
            prediction = "ham"
            confiance = (1 - proba_spam) * 100

        # Affichage du résultat
        st.subheader("📌 Résultat de l'analyse")

        if prediction == "spam":
            st.error("🚨 Attention ! Ce message est un SPAM.")
        else:
            st.success("✅ Ce message est normal (HAM).")

        st.metric(
            "Confiance du modèle",
            f"{confiance:.2f} %"
        )

        # Ajout à l'historique
        st.session_state.historique.append({
            "message": message,
            "resultat": prediction,
            "confiance": f"{confiance:.2f} %"
        })


# Historique
st.divider()

st.subheader("📋 Historique des analyses")

if len(st.session_state.historique) == 0:

    st.info("Aucun message analysé pour le moment.")

else:

    for i, item in enumerate(
        reversed(st.session_state.historique), 1
    ):

        with st.expander(
            f"Message {i} - {item['resultat'].upper()}"
        ):

            st.write("**Message :**", item["message"])

            st.write(
                "**Résultat :**",
                item["resultat"].upper()
            )

            st.write(
                "**Confiance :**",
                item["confiance"]
            )


st.divider()

st.caption(
    "Projet Machine Learning | Algorithme Naive Bayes"
)
