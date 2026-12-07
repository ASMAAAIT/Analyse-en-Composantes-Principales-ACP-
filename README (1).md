# Analyse en Composantes Principales (ACP) sur le jeu de données Iris

Devoir maison n°2 – [Cours], [Université], décembre 2026
Auteur : [Votre nom]

## Objectif

Ce dépôt accompagne mon rapport sur l'Analyse en Composantes Principales (ACP). Il contient le code Python qui applique la méthode au jeu de données Iris (Fisher, 1936), les figures produites et les résultats numériques.

## Le jeu de données

Iris contient 150 fleurs de trois espèces (*setosa*, *versicolor*, *virginica*) décrites par quatre mesures en centimètres : longueur et largeur du sépale, longueur et largeur du pétale. Les données sont fournies avec scikit-learn (`sklearn.datasets.load_iris`), il n'y a donc rien à télécharger.

L'ACP est **normée** (variables centrées et réduites) et n'utilise pas l'espèce ; celle-ci sert uniquement à colorier les points.

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `acp_iris.py` | Script d'analyse : ACP, valeurs propres, chargements, vérification par SVD, figures |
| `eboulis.png` | Éboulis des valeurs propres |
| `plan_factoriel.png` | Individus sur le plan (PC1, PC2), colorés par espèce |
| `cercle_correlations.png` | Cercle des corrélations |
| `rapport_ACP.pdf` | Rapport complet |

## Utilisation

```bash
pip install numpy matplotlib scikit-learn
python acp_iris.py
```

Le script affiche les résultats dans le terminal et enregistre les trois figures dans le dossier courant.

## Résultats principaux

| Composante | Valeur propre | Variance expliquée | Variance cumulée |
|---|---|---|---|
| PC1 | 2,92 | 72,96 % | 72,96 % |
| PC2 | 0,91 | 22,85 % | 95,81 % |
| PC3 | 0,15 | 3,67 % | 99,48 % |
| PC4 | 0,02 | 0,52 % | 100 % |

- Les deux premières composantes conservent environ **96 %** de la variance : on retient k = 2.
- **PC1** est un axe de taille globale, surtout porté par les dimensions des pétales.
- **PC2** est presque entièrement déterminé par la largeur du sépale.
- L'espèce *setosa* est nettement séparée des deux autres dans le plan (PC1, PC2) ; *versicolor* et *virginica* se recouvrent partiellement.

![Éboulis](eboulis.png)

![Plan factoriel](plan_factoriel.png)

![Cercle des corrélations](cercle_correlations.png)

## Méthode en bref

1. Centrer et réduire les variables.
2. Calculer la matrice de corrélation C = XᵀX / (n − 1) et la diagonaliser : C = V Λ Vᵀ.
3. Les colonnes de V sont les axes principaux, les valeurs propres sont les variances sur ces axes.
4. Les composantes principales sont T = XV ; en pratique, le calcul passe par la SVD de X, avec λᵢ = σᵢ² / (n − 1).

Le détail est dans le rapport.

## Références

- Jolliffe, I. T., *Principal Component Analysis*, 2ᵉ éd., Springer, 2002.
- Fisher, R. A., « The use of multiple measurements in taxonomic problems », *Annals of Eugenics*, 7(2), 1936.
- Pedregosa, F. et al., « Scikit-learn: Machine Learning in Python », *JMLR*, 12, 2011.
- Wikipédia, « Analyse en composantes principales », https://fr.wikipedia.org/wiki/Analyse_en_composantes_principales
- S. Brunton, vidéo sur la PCA : [titre et lien exacts].
