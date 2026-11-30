# CRR Pricing Platform

**Pricing d'options par arbres binomiaux, couverture autofinancée et couverture optimisée sous frictions**
(optimisation bayésienne, deep hedging, GJR-GARCH).

![Python](https://img.shields.io/badge/python-3.10%2B-1f3b73) ![Tests](https://img.shields.io/badge/tests-30%20pass%C3%A9s-2e8b57) ![Licence](https://img.shields.io/badge/licence-MIT-c9a227) ![Streamlit](https://img.shields.io/badge/app-Streamlit-c0392b)

Projet réalisé dans le cadre du PI² n°185 *« A CRR pricing platform »* — ESILV, Master 1 Ingénierie financière.
[English version](README.md)

---

## En bref

| | Résultat |
|---|---|
| **Moteur de prix** | 4 arbres (Cox-Ross-Rubinstein, Jarrow-Rudd, Tian, Leisen-Reimer), européen / américain, dividendes, grecques, volatilité implicite |
| **Exactitude** | retrouve le calcul à la main au centime près ; Leisen-Reimer à **5 × 10⁻⁷ €** de Black-Scholes pour N = 1 001, **1 × 10⁻⁷ €** avec Richardson |
| **Couverture dans l'arbre** | réplication exacte sur chaque chemin (écart ≈ 10⁻¹⁴), call et put, avec dividendes |
| **Couverture en marché réaliste** | Heston + 0,5 % de frais : CVaR 95 % de **8,81 €** pour la couverture delta CRR |
| **Optimisation** | stratégie à bande optimisée : **−18,7 %** de CVaR ; l'optimisation bayésienne atteint l'optimum **20 fois sur 20 en 12 évaluations**, contre 15 sur 20 en 32 évaluations pour le PSO |
| **Deep hedging** | réseau à bande de non-transaction (numpy, rétropropagation écrite à la main) : **−22,3 %** de CVaR, avance conservée dans des marchés jamais vus (sauts, GJR-GARCH) |
| **Volatilité** | GARCH vs GJR-GARCH par maximum de vraisemblance, test du rapport de vraisemblance, σ prévu injecté dans le pricer |
| **Logiciel** | package Python, 30 tests `pytest` en intégration continue, application Streamlit 6 onglets, 2 notebooks exécutés, rapport LaTeX de 13 pages |

![Comparaison des stratégies](figures/11_comparaison_strategies.png)

---

## Démarrage rapide

```bash
git clone <url-du-depot> && cd crr-pricing-platform
pip install -r requirements.txt

pytest                          # 30 tests, ~10 s
streamlit run app.py            # application sur http://localhost:8501
python scripts/run_study.py     # régénère tous les résultats et figures (~8 min ; --quick : ~2 min)
```

Utilisation du package :

```python
import sys; sys.path.insert(0, "src")
from crr_platform import Contract, price, greeks, build_tree, hedge_table, implied_vol

c = Contract()                      # cas du rapport : call européen S0 = 100, K = 95, T = 1, u = 1,25, d = 0,80
price(c, N=2)                       # 16.4728  (calcul à la main du rapport)
price(c, N=1001, method="LR")       # 16.8269  (= Black-Scholes à 5e-7 près)
greeks(c)                           # prix, delta, gamma, thêta, vega, rho
price(Contract(S0=50, K=50, r=0.1, sigma=0.4, T=5/12, kind="put", style="american"), 500)   # 4.283 (Hull)
hedge_table(build_tree(c, 4))       # réplication chemin par chemin
implied_vol(17.50, c)               # 0.3342
```

---

## Ce que fait le projet

### 1. Moteur de prix et vérification

L'arbre CRR découpe l'échéance en N périodes ; à chaque période le cours est multiplié par $u = e^{\sigma\sqrt{\Delta t}}$ ou $d = 1/u$.
Le prix s'obtient en remontant l'arbre avec la probabilité risque-neutre $p = (e^{(r-q)\Delta t} - d)/(u-d)$ :

$$V_{i,j} = e^{-r\Delta t}\left[p\,V_{i+1,j+1} + (1-p)\,V_{i+1,j}\right]$$

Le moteur retrouve exactement l'arbre calculé à la main (fractions exactes, test automatisé) et vérifie la condition
d'absence d'arbitrage $d < e^{(r-q)\Delta t} < u$.

<img src="figures/01_arbre_N2.png" width="560">

### 2. Couverture autofinancée

Le vendeur détient $\Delta = e^{-q\Delta t}(V_{u} - V_{d})/(S_{u} - S_{d})$ actions et finance chaque réajustement par le compte
bancaire. Le module `replication` rejoue les $2^N$ chemins : le portefeuille vaut l'option à chaque nœud et paie
exactement la somme due à l'échéance.

![Réplication](figures/02_replication.png)

### 3. Convergence vers Black-Scholes et méthodes accélérées

CRR, Jarrow-Rudd et Tian convergent en $1/N$ avec des oscillations ; **Leisen-Reimer** (inversion de Peizer-Pratt)
converge en $1/N^2$ sans oscillation, et l'extrapolation de Richardson gagne encore deux ordres de grandeur.

![Convergence](figures/03_convergence_methodes.png)

### 4. Extensions : grecques, volatilité implicite, options américaines

Grecques lues dans l'arbre (identiques à Black-Scholes à 10⁻⁴ près), volatilité implicite par la méthode de Brent,
options américaines avec frontière d'exercice anticipé (exemple de référence de Hull retrouvé).

![Put américain](figures/05_put_americain.png)

### 5. La couverture dans un marché réaliste

La réplication parfaite suppose une volatilité constante, un réajustement continu et pas de frais. On simule des marchés
qui violent ces hypothèses — **Heston** (volatilité stochastique, ρ = −0,7), **Bates** (Heston + sauts), **GJR-GARCH** —
avec réajustement hebdomadaire et 0,5 % de frais, et on mesure la **CVaR 95 %** du P&L du vendeur (perte moyenne dans
les 5 % pires scénarios).

| | sans frais | frais 0,5 % |
|---|---|---|
| CVaR 95 % | 6,58 € | 8,81 € |
| Probabilité de perte | 41 % | 69 % |

Réajuster plus souvent réduit l'erreur de modèle mais augmente les frais : avec 0,5 % de frais, l'optimum est
hebdomadaire.

<img src="figures/07_frequence_frais.png" width="620">

### 6. Optimisation : PSO contre optimisation bayésienne

La stratégie garde la logique CRR avec deux réglages : la volatilité de couverture $\sigma_h$ (idée de Leland, 1985) et
une **bande de non-transaction** de demi-largeur $h$ (Whalley & Wilmott, 1997). On minimise la CVaR, estimée par
Monte-Carlo, avec trois optimiseurs boîte noire à **budget égal (60 évaluations, 20 graines)** :

| | Atteint l'optimum | Évaluations nécessaires | CVaR hors échantillon | Écart-type entre graines |
|---|---|---|---|---|
| Recherche aléatoire | 35 % | 28 | 7,207 € | 0,060 € |
| PSO (méthode de l'an dernier) | 75 % | 32 | 7,171 € | 0,026 € |
| **Optimisation bayésienne** (GP + EI) | **100 %** | **12** | **7,161 €** | **0,001 €** |

![Benchmark des optimiseurs](figures/09_benchmark_optimiseurs.png)

Le réglage optimal ($\sigma_h \approx 43\,\%$, bande fine) couvre plus fort que le σ du marché : avec une corrélation
négative, la volatilité explose pendant les krachs.

### 7. Deep hedging

Un perceptron (4 → 32 → 32 → 3) place à chaque date une bande autour du delta CRR à partir de l'état du marché
(temps, moneyness, delta, volatilité récente) et minimise directement la CVaR (écriture de Rockafellar-Uryasev).
Le gradient est calculé par rétropropagation à travers les 52 dates, en numpy, et vérifié par différences finies.

| Stratégie (Heston, 50 000 trajectoires de test) | CVaR 95 % | Gain | Frais payés |
|---|---|---|---|
| Delta CRR | 8,81 € | — | 1,66 € |
| Leland (σ = 34,3 %) | 8,27 € | −6,2 % | 1,63 € |
| Bande optimisée (PSO) | 7,15 € | −18,8 % | 1,24 € |
| Bande optimisée (bayésien) | 7,16 € | −18,7 % | 1,27 € |
| **Deep hedging** | **6,85 €** | **−22,3 %** | **1,20 €** |

![Deep hedging](figures/10_deep_hedging.png)

### 8. Robustesse

Les stratégies, figées, sont testées dans des marchés qu'elles n'ont jamais vus. Elles gardent leur avance dans les
marchés avec frictions ; dans le monde idéal de Black-Scholes, le réseau fait en revanche moins bien que le delta CRR
(6,13 € contre 5,51 €) : il a appris une protection contre l'effet de levier de Heston, inutile quand la volatilité est
constante. C'est la limite principale du deep hedging, documentée dans le rapport.

![Robustesse](figures/12_robustesse.png)

### 9. Volatilité : GARCH vs GJR-GARCH

Estimation par maximum de vraisemblance, test du rapport de vraisemblance ($H_0 : \gamma = 0$), prévision de la
variance sur la durée de vie de l'option et injection du σ prévu dans le pricer (en un clic dans l'application,
à partir d'un CSV de cours).

![GJR-GARCH](figures/13_gjr_garch.png)

---

## Application

`streamlit run app.py` — six onglets :

1. **Prix et arbre** : arbre dessiné (exercice anticipé surligné), prix selon S₀ et σ, export CSV des nœuds
2. **Couverture** : rejeu chemin par chemin, contrôle de réplication
3. **Convergence** : les quatre méthodes contre Black-Scholes
4. **Grecques et volatilité implicite**
5. **Monde réel** : choix du marché (Heston, Bates, GJR-GARCH, Black-Scholes), frais, fréquence ; réglage manuel,
   optimisation bayésienne / PSO, deep hedging (modèle pré-entraîné ou entraînement à la demande), comparaison
6. **Volatilité GARCH** : import d'un historique de cours, choix du modèle, σ prévu injectable dans la plateforme

Déploiement gratuit : pousser le dépôt sur GitHub, puis [share.streamlit.io](https://share.streamlit.io) → *Create app*
→ fichier principal `app.py`.

---

## Structure du dépôt

```
crr-pricing-platform/
├── app.py                        application Streamlit
├── src/crr_platform/
│   ├── lattice.py                arbres CRR / JR / Tian / LR, américain, grecques, vol implicite
│   ├── replication.py            couverture autofinancée chemin par chemin
│   ├── convergence.py            convergence, moyenne pair/impair, Richardson
│   ├── black_scholes.py          formules fermées et grecques
│   ├── market.py                 Heston, Bates, GJR-GARCH, P&L avec frais, CVaR
│   ├── hedging.py                stratégie à bande, Leland, fonction objectif
│   ├── optimize.py               grille, PSO, optimisation bayésienne
│   ├── deep_hedging.py           réseau à bande de non-transaction (numpy)
│   ├── garch.py                  GARCH / GJR-GARCH, prévision, lecture de CSV
│   └── plotting.py               style des figures
├── tests/                        30 tests pytest
├── notebooks/
│   ├── 01_pricing_et_couverture.ipynb
│   └── 02_couverture_sous_frictions.ipynb
├── scripts/run_study.py          étude complète reproductible (figures en français)
├── scripts/run_study_en.py       même étude, figures en anglais (figures/en, results/en)
├── results/                      tableaux CSV, summary.json, modèle pré-entraîné
├── figures/                      figures de l'étude
├── data/sample_prices.csv        série de démonstration (simulée)
└── docs/
    ├── rapport_technique.pdf     rapport complet (13 pages)
    ├── synthese_vulgarisee.pdf   présentation non technique (7 pages)
    ├── technical_report.pdf      rapport complet en anglais
    └── overview.pdf              synthèse en anglais
```

---

## Limites et perspectives

- **Risque de modèle** : les résultats de couverture reposent sur des marchés simulés ; étape suivante : backtest sur
  l'historique réel des données anonymisées.
- **Deep hedging** : entraîner sur un mélange de marchés pour réduire le sur-apprentissage observé sous Black-Scholes ;
  ajouter la variance GJR-GARCH filtrée en entrée du réseau.
- **Calibration** : calibrer Heston / SABR sur une surface de volatilité implicite, problème à 4-5 paramètres où un
  optimiseur global (bayésien, PSO, CMA-ES) prend tout son sens.

## Références

Cox, Ross & Rubinstein (1979) · Jarrow & Rudd (1983) · Tian (1993) · Leisen & Reimer (1996) · Black & Scholes (1973) ·
Heston (1993) · Leland (1985) · Whalley & Wilmott (1997) · Rockafellar & Uryasev (2000) · Kennedy & Eberhart (1995) ·
Jones, Schonlau & Welch (1998) · Buehler, Gonon, Teichmann & Wood (2019) · Imaki et al. (2021) ·
Glosten, Jagannathan & Runkle (1993) · Lord, Koekkoek & van Dijk (2010). Détails dans `docs/rapport_technique.pdf`.

## Auteurs

**Dorian PAYET** et **William GUERRIN GARNIER** — ESILV, Master 1 Ingénierie financière.

Licence MIT.
