# Prediction de la reussite academique

Application Streamlit de reperage pedagogique des eleves susceptibles d'avoir une
difficulte academique, definie par `G3 < 10/20`, a partir du jeu UCI Student
Performance (mathematiques).

## Environnement

- Python 3.14.0
- scikit-learn 1.9.1 (version utilisee pour regenerer `models/best_model.pkl`)

Installer les dependances puis entrainer et lancer l'application depuis la racine
du projet :

```powershell
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Entrainement

`train_model.py` reprend la methode du notebook : lecture du CSV separe par `;`,
creation de la cible binaire, exclusion de `G3` et `absences`, puis separation
stratifiee train/test (20 %, graine 42). Le pretraitement (imputation mediane et
standardisation des variables numeriques; imputation modale et encodage one-hot
des variables categorielles) est integre au pipeline avec une regression
logistique. Il est donc ajuste uniquement sur le train. Le jeu de test sert
seulement a l'evaluation finale. Le script affiche accuracy, precision, rappel,
F1 et matrice de confusion, puis sauvegarde le pipeline complet.

Sur les donnees presentes dans `data/student-mat.csv`, les resultats de reference
sont : accuracy 0.949, precision 0.958, rappel 0.885, F1 0.920 et matrice
`[[52, 1], [3, 23]]`. Ils sont des controles, pas des parametres a optimiser.

## Limite d'usage

Ce projet est un prototype pedagogique base sur un petit jeu de donnees de deux
etablissements portugais. Une estimation ne doit pas servir a sanctionner un
eleve ni remplacer l'appreciation d'un enseignant.
