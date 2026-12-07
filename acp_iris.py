"""ACP normee sur le jeu de donnees Iris (Fisher, 1936).

Produit :
  - eboulis.png            : eboulis des valeurs propres
  - plan_factoriel.png     : individus sur le plan (PC1, PC2), colores par espece
  - cercle_correlations.png: cercle des correlations (PC1, PC2)
et affiche les valeurs propres, la variance expliquee et les chargements.

Dependances : numpy, matplotlib, scikit-learn
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Donnees, centrage et reduction
iris = load_iris()
noms = ["Longueur sepale", "Largeur sepale", "Longueur petale", "Largeur petale"]
X = StandardScaler().fit_transform(iris.data)
n, p = X.shape

# 2. ACP (scikit-learn utilise la SVD)
pca = PCA()
T = pca.fit_transform(X)
ratio = pca.explained_variance_ratio_
lam = ratio * p   # valeurs propres de la matrice de correlation (somme = p = 4)

print("Valeurs propres      :", np.round(lam, 3), "(somme =", round(lam.sum(), 3), ")")
print("Variance expliquee % :", np.round(100 * ratio, 2))
print("Variance cumulee   % :", np.round(100 * np.cumsum(ratio), 2))
print("\nChargements (axes principaux, lignes = axes) :")
print(np.round(pca.components_, 3))

# Correlation variables / composantes = chargement * sqrt(valeur propre)
corr = pca.components_.T * np.sqrt(lam)
print("\nCorrelations variables-composantes (PC1, PC2) :")
for nom, c in zip(noms, corr[:, :2]):
    print(f"  {nom:16s} {c[0]:6.2f} {c[1]:6.2f}")

# Verification par la SVD : lambda_i = sigma_i^2 / n (variables reduites avec ddof = 0)
_, S, _ = np.linalg.svd(X, full_matrices=False)
print("\nVerification SVD :", np.round(S**2 / n, 3))

# 3. Figure 1 : eboulis
plt.figure(figsize=(6, 4))
plt.bar(range(1, p + 1), lam, color="steelblue")
plt.plot(range(1, p + 1), lam, "o-", color="darkred")
plt.axhline(1, ls="--", color="gray", label="Critere de Kaiser (lambda = 1)")
plt.xlabel("Composante")
plt.ylabel("Valeur propre")
plt.title("Eboulis des valeurs propres")
plt.xticks(range(1, p + 1))
plt.legend()
plt.tight_layout()
plt.savefig("eboulis.png", dpi=200)
plt.close()

# 4. Figure 2 : plan factoriel
plt.figure(figsize=(6, 5))
for k, nom_espece in enumerate(iris.target_names):
    m = iris.target == k
    plt.scatter(T[m, 0], T[m, 1], label=nom_espece, alpha=0.8)
plt.axhline(0, color="gray", lw=0.5)
plt.axvline(0, color="gray", lw=0.5)
plt.xlabel(f"PC1 ({100 * ratio[0]:.1f} %)")
plt.ylabel(f"PC2 ({100 * ratio[1]:.1f} %)")
plt.title("Plan factoriel (PC1, PC2)")
plt.legend()
plt.tight_layout()
plt.savefig("plan_factoriel.png", dpi=200)
plt.close()

# 5. Figure 3 : cercle des correlations
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray"))
for nom, c in zip(noms, corr[:, :2]):
    ax.arrow(0, 0, c[0], c[1], head_width=0.03, color="darkred", length_includes_head=True)
    ax.text(c[0] * 1.1, c[1] * 1.1, nom, ha="center", va="center")
ax.axhline(0, color="gray", lw=0.5)
ax.axvline(0, color="gray", lw=0.5)
ax.set_xlim(-1.3, 1.3)
ax.set_ylim(-1.3, 1.3)
ax.set_aspect("equal")
ax.set_xlabel(f"PC1 ({100 * ratio[0]:.1f} %)")
ax.set_ylabel(f"PC2 ({100 * ratio[1]:.1f} %)")
ax.set_title("Cercle des correlations")
plt.tight_layout()
plt.savefig("cercle_correlations.png", dpi=200)
plt.close()

print("\nFigures enregistrees : eboulis.png, plan_factoriel.png, cercle_correlations.png")
