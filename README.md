# Churn télécom : qui contacter, et combien ça rapporte

Prédire quels clients d'un opérateur télécom vont résilier dans les 3 mois, puis transformer ces prédictions en une campagne de fidélisation chiffrée.

> **Résumé (FR)**
> - **Le problème :** un opérateur veut envoyer une offre de fidélisation aux clients qui risquent de partir. Chaque offre coûte de l'argent, et on suppose qu'elle ne convainc qu'environ un client sur trois. La vraie question n'est pas « le modèle est-il précis ? », mais **« qui contacter pour que la campagne soit rentable ? »**.
> - **Le modèle :** à partir de 9 mois de comportement client, un modèle de gradient boosting repère les futurs départs avec une grande précision (PR-AUC de 0,95, mesurée en validation croisée imbriquée sur des clients que le modèle n'a pas vus).
> - **La décision :** en contactant environ **12 % des clients**, on touche **66 % des départs**, avec un gain net estimé **entre +6 800 et +13 000** selon la réaction des clients déjà inactifs, contre une perte de −12 966 si l'on contactait tout le monde. La campagne reste rentable sous toutes les hypothèses testées, y compris les plus prudentes.
> - **La rigueur :** le projet corrige plusieurs erreurs de ma première version universitaire (voir « Ce qui a changé »).
>
> **Summary (EN)**
> - **The problem:** a telecom operator wants to send a retention offer to customers likely to leave. Each offer costs money and is assumed to work about one time in three, so the real question is **"who should we contact so the campaign pays for itself?"**
> - **The model:** using 9 months of customer behaviour, a gradient boosting model identifies future churners very accurately (PR-AUC 0.95, measured with nested cross-validation on customers the model has not seen).
> - **The decision:** contacting about **12% of customers** reaches **66% of churners**, for an estimated net gain **between +6,800 and +13,000** depending on how already-inactive customers respond, versus a loss of −12,966 if everyone were contacted. The campaign stays profitable under every assumption tested, including the most cautious ones.
> - **Rigour:** the project fixes several errors from my first academic version (see "Ce qui a changé").
>
> *Les termes techniques sont expliqués dans le [lexique](#lexique).*

![Courbe de profit : la règle du gain attendu (point vert) fait mieux que le meilleur seuil choisi après coup, et contacter tout le monde fait perdre de l'argent](reports/figures/profit_curve_full.png)

## Le problème métier

Un opérateur veut envoyer une offre de fidélisation avant que ses clients ne partent. Chaque offre coûte de l'argent et ne convainc qu'une partie des clients. La question n'est donc pas « le modèle est-il précis ? » mais **« quels clients contacter pour que la campagne soit rentable ? »**.

**Données :** [Iranian Churn dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) (UCI), 3 150 clients, 13 variables.
D'après la documentation UCI, toutes les variables résument les **9 premiers mois** d'abonnement, et le churn est l'état du client **à la fin du 12e mois** : les 3 mois intermédiaires sont le délai laissé pour agir.
Dans cet échantillon, 15,7 % des clients sont partis (495). Un modèle qui prédirait « personne ne part » aurait donc déjà 84,3 % de bonnes réponses : c'est pourquoi le taux de bonnes réponses (*accuracy*) n'est pas utilisé.

## Lexique

| Terme | Ce que ça veut dire |
|---|---|
| **Churn** | La résiliation d'un client : il quitte l'opérateur. Un *churner* est un client qui part. |
| **Fidélisation (rétention)** | Les actions pour garder un client qui risque de partir, ici une offre commerciale. |
| **Score / probabilité de churn** | Le risque de départ estimé par le modèle pour chaque client, entre 0 et 1. |
| **Validation croisée** | On découpe les clients en 5 groupes ; le modèle apprend sur 4 et il est testé sur le 5e, à tour de rôle. Chaque client est ainsi évalué par un modèle qui ne l'a jamais vu. |
| **Validation croisée imbriquée** | Une validation croisée à l'intérieur d'une autre : la boucle intérieure règle le modèle, la boucle extérieure le teste. Le réglage ne « triche » jamais en voyant les clients de test. |
| **ROC-AUC** | La probabilité que le modèle donne un score plus élevé à un client qui part qu'à un client qui reste. 0,5 = hasard, 1 = parfait. |
| **PR-AUC** | Mesure si les clients jugés les plus à risque partent vraiment. Adaptée quand les départs sont rares : un modèle au hasard obtient 0,157 (le taux de churn), un modèle parfait 1. |
| **Taux de capture et lift** | Le taux de capture est la part de tous les départs qu'on retrouve parmi les 20 % de clients jugés les plus à risque (ici 95 %). Le lift compare ce résultat au hasard : 95 % ÷ 20 % = 4,75, soit 4,75 fois mieux qu'un ciblage au hasard. |
| **Gain attendu** | Ce que rapporte en moyenne le fait de contacter un client : probabilité de départ × taux de succès de l'offre × valeur du client − coût de l'offre. |
| **Calibration** | Vérifie que les probabilités sont justes : parmi les clients à qui le modèle donne 50 % de risque, environ la moitié doivent partir. |
| **Score de Brier** | L'erreur moyenne des probabilités : plus il est bas, mieux c'est. |
| **Importance par permutation** | La perte de performance quand on mélange une variable au hasard : plus elle est grande, plus la variable compte. |
| **Test A/B** | On compare deux groupes tirés au hasard, l'un qui reçoit l'offre et l'autre non, pour mesurer l'effet réel de l'offre. |

## Résultats clés

Tous les scores viennent d'une **validation croisée imbriquée, stratifiée et groupée à 5 plis** : les hyperparamètres sont réglés dans une boucle intérieure, et le modèle est évalué sur des plis qu'il n'a pas vus.

| Modèle | ROC-AUC | PR-AUC | Taux de capture dans le top 20 % |
|---|---|---|---|
| Régression logistique (référence) | 0,939 | 0,778 | 79 % |
| Gradient boosting réglé (**retenu**) | 0,987 | 0,947 | 95 % |
| Gradient boosting réglé, version **alerte précoce** | 0,978 | 0,906 | 93 % |

Un modèle au hasard a une PR-AUC de 0,157. L'écart-type de la PR-AUC entre les plis est d'environ 0,03.
La régression logistique est évaluée avec la même validation croisée groupée et stratifiée, mais sans réglage ; les lignes de gradient boosting utilisent la validation croisée imbriquée.

> **Ce que ça veut dire.** Le modèle retenu classe très bien les clients : si l'on contacte les 20 % qu'il juge les plus à risque, on y retrouve 95 % de ceux qui vont réellement partir. La régression logistique, plus simple, en retrouve 79 %.

**Deux versions du modèle.** Toutes les variables sont mesurées pendant les 9 premiers mois, donc avant le départ : il n'y a pas de fuite d'information dans le temps. Mais deux d'entre elles, `complains` (le client s'est plaint) et `is_inactive` (le client n'utilise plus le service), signalent souvent une **décision déjà prise** : 75 % des clients qui partent sont déjà inactifs au 9e mois. La version *alerte précoce* retire ces deux variables pour repérer les clients qui partiront alors qu'ils sont encore actifs et satisfaits en apparence, c'est-à-dire ceux qu'on peut encore convaincre. Elle garde l'essentiel de la performance.

### Des scores à l'argent

Hypothèses : coût d'une offre = 10, taux de succès = 30 %, valeur sauvée = `customer_value`. Les unités sont celles de `customer_value`, qui ne sont pas documentées.

| Politique | Clients contactés | Départs touchés | Gain net |
|---|---|---|---|
| Contacter tout le monde | 100 % | 100 % | **−12 966** |
| Top 19 % par probabilité de départ (seuil choisi après coup) | 19 % | 94 % | +11 330 |
| **Règle du gain attendu** (applicable) | **12 %** | **66 %** | **+13 054** |
| Règle du gain attendu, modèle alerte précoce | 13 % | 63 % | +12 004 |

La règle contacte un client quand `probabilité × taux de succès × valeur − coût > 0`. Elle fait mieux qu'un simple classement par probabilité, car elle tient aussi compte de la valeur du client.

> **Ce que ça veut dire.** Contacter tout le monde fait perdre de l'argent : on paie une offre à des milliers de clients qui ne seraient jamais partis. Le meilleur gain s'obtient en ne contactant qu'une minorité de clients (entre 12 % et 19 % selon la méthode), ceux pour qui le risque de départ et la valeur justifient le coût de l'offre.
> La ligne « seuil choisi après coup » n'est pas applicable en pratique : on ne connaît le meilleur seuil qu'une fois les départs observés. Elle sert de point de comparaison. La règle du gain attendu, elle, se calcule **avant** la campagne, et fait encore mieux.
> Sur la courbe de profit (en haut de cette page), le point vert de la règle du gain attendu est au-dessus de la courbe : il fait mieux que le meilleur seuil possible, en contactant moins de clients.

**Robustesse aux hypothèses.** La campagne reste rentable sur toute la grille d'hypothèses (taux de succès de 10 % à 50 %, coût de 5 à 20). Dans le pire cas (10 % de succès, coût de 20), elle rapporte encore +863 (+532 pour le modèle alerte précoce), mais ne contacte que 2 % des clients.

**Et si les clients déjà inactifs étaient plus difficiles à convaincre ?** **71 %** des clients contactés par la règle sont déjà inactifs au 9e mois, et ils apportent 7 463 des 13 054 de gain, en supposant que l'offre les convainc aussi souvent (30 %) que les clients actifs. C'est optimiste.
Dans un scénario où l'offre ne convainc que **10 %** des clients inactifs :

| Modèle | Même liste de contacts | Règle recalculée avec 10 % pour les inactifs |
|---|---|---|
| Complet | +6 272 (12,2 % contactés) | **+6 786** (8,2 % contactés) |
| Alerte précoce | +5 387 (13,3 % contactés) | **+5 817** (9,1 % contactés) |

> **Ce que ça veut dire.** Le gain est divisé par deux environ, mais la campagne reste rentable. Il faut donc présenter ce chiffre comme une **fourchette** (de +6 800 à +13 000 selon la réaction des clients inactifs) plutôt que comme une certitude. Seul un test A/B de l'offre permettra de savoir quel scénario est le bon.

**Calibration.** Les probabilités prédites correspondent aux taux observés dans les déciles à haut risque (par exemple 0,49 prédit contre 0,52 observé), ce dont la règle du gain attendu a besoin. Score de Brier de 0,030, contre 0,132 pour une prédiction constante.

> **Ce que ça veut dire.** Quand le modèle annonce « environ 50 % de risque », environ la moitié de ces clients partent vraiment. On peut donc utiliser ses probabilités directement dans un calcul d'argent, et pas seulement pour classer les clients.

Analyse commentée : [EDA](notebooks/01_eda.ipynb), [analyse des variables](notebooks/02_feature_analysis.ipynb), [comparaison des modèles](notebooks/03_model_comparison.ipynb).

## Démarche

1. **Validation des données** (`data.py`) : noms de colonnes normalisés (le fichier brut contient des doubles espaces), colonnes attendues, aucune valeur manquante, valeurs autorisées. Testé.
2. **Analyse exploratoire** (`notebooks/01_eda.ipynb`) : une méthode statistique par type de variable (khi-deux et V de Cramér pour les variables catégorielles, Mann-Whitney pour les numériques, Spearman pour les corrélations).
3. **Variables** (`features.py`) : transformations déterministes uniquement, donc sans fuite d'information.
4. **Modélisation** (`train.py`, `compare.py`, `tune.py`) : pipelines, validation croisée groupée, quatre modèles comparés, réglage par validation croisée imbriquée.
5. **Couche de décision** (`evaluate.py`) : gain attendu, courbe de profit, analyse de sensibilité, scénario des clients inactifs.
6. **Interprétation** (`explain.py`) : calibration, importance par permutation, profil des clients ciblés.
7. **Mise en production** (`final.py`, `predict.py`) : modèles finaux et commande de scoring qui produit la liste des clients à contacter.

## Ce que montrent les données

- **L'usage est le signal le plus fort.** Les clients qui partent utilisent le service environ 3 fois moins (médiane de 1 182 secondes d'appel contre 3 530). `frequency_of_use` est la variable la plus importante dans les deux versions du modèle.
- **Les plaintes et l'inactivité sont des signaux forts mais incomplets.** 83 % des clients qui se plaignent partent, mais seuls 40 % des départs se sont plaints ; 75 % des départs étaient déjà inactifs. Les 125 départs encore actifs sont ceux qu'une campagne peut réellement sauver, et le modèle garde sur eux une PR-AUC de 0,93 (version complète) et 0,85 (alerte précoce).
- **`call_failure` (appels échoués) et `subscription_length` (ancienneté) ne distinguent pas les départs à elles seules** (AUC de 0,53 chacune, où 0,5 = aucune distinction), **mais comptent beaucoup une fois l'usage pris en compte**.
- **Les clients qui partent ne représentent que 4,2 % de la valeur totale** (pour 15,7 % des clients) : les offres de fidélisation doivent donc être peu coûteuses.
- **Les clients sous contrat ne partent presque jamais** (2,4 %), mais cela ne prouve pas que le contrat *cause* la fidélité.

> **Ce que ça veut dire.** Le premier signe d'un départ est une baisse d'utilisation, bien avant la plainte ou la résiliation. Un client qui part n'a souvent rien dit : surveiller la fréquence des appels permet de le repérer à temps. Les appels échoués ou l'ancienneté ne suffisent pas seuls, mais aident le modèle à affiner son jugement quand on les combine avec l'usage.

## En production : surveiller et réentraîner le modèle

Les données ne contiennent pas de dates, donc ce suivi ne peut pas être démontré ici. Voici comment il serait organisé dans un vrai déploiement.

- **Stabilité des variables.** Chaque mois, comparer la distribution des variables des nouveaux clients à celle des données d'apprentissage avec l'indice de stabilité de population (PSI). Un PSI supérieur à 0,2, seuil usuel, sur une variable importante comme `frequency_of_use` signale un changement de comportement à examiner.
- **Calibration dans le temps.** Comparer le taux de départ prédit au taux observé, une fois les départs connus. Les départs ne sont observés que 3 mois après le score : il faut donc prévoir ce délai avant de juger le modèle.
- **Résultats de la campagne.** Suivre, grâce au groupe témoin du test A/B, le vrai taux de succès de l'offre et le gain réel, puis mettre à jour les hypothèses de `config/config.yaml`.
- **Réentraînement.** Réentraîner le modèle chaque trimestre avec les départs nouvellement observés, ou plus tôt si le PSI ou l'écart de calibration dépasse les seuils. Le nouveau modèle ne remplace l'ancien que s'il fait mieux sur les mêmes données de validation.

## Ce qui a changé par rapport à la version universitaire

Ce projet reprend un projet de scoring réalisé à l'université (SAS et Python). Erreurs trouvées et corrigées :

- Le taux de bonnes réponses de la régression logistique (85,1 %) venait d'une erreur de code ; la matrice de confusion donne 90,0 %. Ce taux est désormais remplacé par la PR-AUC, le rappel et le lift, adaptés à une cible déséquilibrée.
- Les 300 lignes en double (9,5 %) étaient passées inaperçues. Elles sont conservées, mais jamais réparties entre apprentissage et test. Un test de sensibilité ne montre aucun effet de fuite (écart de PR-AUC inférieur à 0,003).
- Les modèles étaient comparés sur des jeux de test différents, sans graine aléatoire fixée. Tous les modèles partagent désormais les mêmes plis.
- `age` est un recodage de `age_group` (5 valeurs), pas un âge réel. `age_group` n'a pas un effet monotone et `charge_amount` va jusqu'à 10, pas 9 ; les deux sont traités en conséquence.
- Les hyperparamètres n'étaient pas réglés. Ils le sont maintenant, par validation croisée imbriquée.

## Limites

- **Les variables `is_inactive` (issue de `status`) et `complains` sont mesurées sur les 9 premiers mois**, comme les autres, mais elles traduisent souvent une décision de départ déjà prise. D'où les deux versions du modèle et le scénario des clients inactifs.
- **Un modèle de churn prédit qui va partir, pas qui réagira à l'offre.** Le taux de succès est supposé identique pour tous les clients ciblés ; il est probablement plus faible pour les clients déjà inactifs. Seul un test A/B (voire un modèle d'*uplift*) peut le mesurer.
- **Les hypothèses business sont inventées** (coût, taux de succès), et l'unité de `customer_value` est inconnue. Les résultats montrent une sensibilité, pas une prévision.
- **Le taux de churn de 15,7 % est celui de l'échantillon**, pas forcément le taux réel de l'opérateur.
- **Associations ne veut pas dire causes.** Les recommandations comme améliorer la qualité du réseau ou pousser les contrats nécessitent des tests A/B.
- **Pas de dates ni d'identifiant client** dans les données : pas de validation dans le temps, et les clients sont identifiés par leur position dans le fichier. Les doublons ne peuvent pas être distingués.
- Certains hyperparamètres réglés se situent en bordure de la grille de recherche.
- Les 125 départs encore actifs rendent les mesures sur les clients actifs plus incertaines.

## Recommandations

1. Utiliser la règle du gain attendu pour contacter environ 12 % des clients, en présentant le gain comme une fourchette (+6 800 à +13 000).
2. Lancer d'abord la campagne sous forme de **test A/B** pour mesurer le vrai taux de succès de l'offre, en particulier auprès des clients déjà inactifs.
3. Traiter les plaintes en priorité, tout en gardant à l'esprit que la plupart des clients qui partent ne se plaignent jamais.
4. Surveiller les baisses de fréquence d'appel comme signal d'alerte précoce.
5. Étudier les appels échoués avec les équipes réseau.
6. Tester, plutôt que supposer, que les contrats réduisent le churn.

## Lancer le projet

Python 3.10+. Télécharger `Customer Churn.csv` depuis la [page UCI](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) et le placer dans `data/raw/`.

**Mac / Linux**

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test
make final      # entraîner et sauvegarder les modèles
make predict    # liste des clients à contacter dans data/processed/
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest -q
python -m churn.final
python -m churn.predict
```

Autres étapes : `python -m churn.train` (référence), `python -m churn.compare` (modèles, contrôle des doublons, ablation), `python -m churn.tune` (validation croisée imbriquée), `python -m churn.evaluate` (profit et scénarios), `python -m churn.explain` (calibration, importance). Les hypothèses se règlent dans `config/config.yaml`.

## Organisation du dépôt

```
config/       hypothèses business, chemins, graine aléatoire
data/         raw/ (non versionné), processed/ (généré)
docs/         documentation complète du projet (français)
notebooks/    01_eda, 02_feature_analysis, 03_model_comparison
tools/        make_notebooks.py (régénère les notebooks 02 et 03)
src/churn/    data, features, train, compare, tune, evaluate, explain, final, predict
tests/        41 tests pytest
models/       modèles sauvegardés (générés, non versionnés)
reports/figures/
```

Documentation détaillée : [docs/documentation_projet.md](docs/documentation_projet.md).

## Autrice

Essoréké Kiheou
- Master Monnaie Banque Finance Assurance, parcours Analyse Quantitative et Marketing de l'Assurance, Institut du Risque et de l'Assurance (IRA), Le Mans Université
- Master Études économiques et statistiques, Université Lumière Lyon 2

[GitHub](https://github.com/essoreke-analyse) · [LinkedIn](https://www.linkedin.com/in/essor%C3%A9k%C3%A9-kiheou-93996541b/)

Données : Iranian Churn, UCI Machine Learning Repository, https://doi.org/10.24432/C5JW3Z
