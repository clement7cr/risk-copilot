# risk-copilot : méthodologie détaillée

Ce document explique **ce que fait le copilote, pourquoi il est construit ainsi, et comment on prouve qu'il
fonctionne**. Les chiffres cités sortent tous des outils, sur la simulation de référence (seed 100).

Sommaire :

1. Le métier automatisé
2. Qu'est-ce qu'un agent IA ?
3. Architecture : qui calcule, qui décide
4. Les outils, contrôle par contrôle
5. La procédure d'enquête (SOP) et l'algèbre du reversal
6. Un seul book : le capital FRTB-SA du book dont on explique le PnL
7. Les garde-fous
8. L'évaluation
9. Brancher un vrai modèle : Claude, modèle local, MCP
10. Limites
11. Phrases prêtes pour l'entretien

---

## 1. Le métier automatisé

Chaque matin, un analyste PnL / market risk refait la même routine :

1. **Lire le PnL** de chaque desk et son **explain**, c'est-à-dire la part du PnL expliquée par les
   sensibilités (delta, gamma, vega, etc.).
2. **Enquêter sur l'inexpliqué** (`unexplained = HPL - PnL expliqué`). L'écart peut venir :
   - d'une erreur de données de marché ;
   - d'une erreur de position ;
   - de l'erreur d'hier qui se retourne ;
   - d'un vrai mouvement de marché que les grecques captent mal.
3. **Expliquer la variation du capital réglementaire.**
4. **Rédiger le rapport du matin** et escalader ce qui est matériel.

Les étapes 2 et 4 prennent l'essentiel du temps et suivent une procédure écrite (le SOP, *standard operating
procedure*). C'est cette partie que le copilote automatise. **La décision reste humaine** : le copilote
propose, un humain valide.

## 2. Qu'est-ce qu'un agent IA ?

Un **agent** est un modèle de langage (LLM) placé dans une **boucle** avec des **outils** :

```
tâche -> le modèle choisit un outil et ses arguments -> le programme exécute l'outil
      -> le résultat est rendu au modèle -> le modèle choisit l'outil suivant ... -> réponse finale
```

Le modèle ne calcule rien et n'accède à rien directement. Il **décide quoi regarder ensuite**, comme un
analyste qui choisit quel contrôle lancer. Les outils sont des fonctions Python ordinaires, décrites au modèle
par un nom, une description et un schéma JSON des arguments.

Ce qui sépare un agent fiable d'une démo :

* **ce qu'il a le droit de faire** : ici, uniquement lire ;
* **ce qu'on vérifie dans sa réponse** : ici, les chiffres, les preuves et la politique d'escalade ;
* **comment on le mesure** : ici, sur 326 cas étiquetés.

## 3. Architecture : qui calcule, qui décide

Trois couches :

| Couche | Rôle | Déterministe ? |
|---|---|---|
| Moteurs (`pnl-explain-engine`, `frtb-sa-engine`) | Calculent le PnL, l'explain, les contrôles, le capital | oui |
| Outils (`tools/`) | Exposent les moteurs en lecture seule et valident les appels | oui |
| Agent (`agent/`) | Choisit les contrôles, teste les hypothèses, rédige | non (si LLM) |

Le principe : **le calcul est fait par les moteurs, l'orchestration et la rédaction par le modèle.** Un LLM se trompe en
arithmétique et peut inventer des chiffres plausibles. On ne lui laisse donc produire aucun chiffre lui-même.
Il dispose d'un outil `calculate` pour toute valeur dérivée (somme, ratio, pourcentage).

**Séparation vue analyste / vérité terrain.** La simulation sait quel incident a été injecté et où. Cette
information est rangée dans `GroundTruth`, lue uniquement par l'évaluation. Les outils ne lisent qu'un
`AnalystView`, qui contient ce qu'un analyste verrait vraiment :

* le PnL front-office (FO) ;
* l'explain du système de risque ;
* les données de marché des deux systèmes ;
* les positions des deux systèmes ;
* les alarmes du détecteur.

Un test vérifie que le mot « incident » ou le nom d'un type d'incident n'apparaît jamais dans une sortie d'outil.

**Indépendance vis-à-vis du modèle.** La même boucle peut faire tourner :

* Claude, via l'API Messages ;
* un modèle local, via une API compatible OpenAI (par exemple Ollama) ;
* le **SOP déterministe**, codé en Python.

Les trois passent par les mêmes outils et les mêmes garde-fous. C'est ce qui rend la comparaison honnête.

## 4. Les outils, contrôle par contrôle

### 4.1 Rapport PnL (`get_pnl_report`)

Pour chaque desk, l'outil donne :

* le HPL officiel (réévaluation complète FO) ;
* le PnL expliqué par grecque ;
* l'inexpliqué ;
* un **z-score robuste** de l'inexpliqué sur 60 jours : z = (x − médiane) / (1,4826 × MAD).

Le facteur 1,4826 rend la MAD comparable à un écart-type sous une loi normale. La médiane et la MAD ne sont
pas contaminées par les incidents passés, contrairement à la moyenne et à l'écart-type.

Il donne aussi le ratio d'alarme du détecteur du projet 1. Il y a alarme quand le score dépasse son quantile
99 % calculé en walk-forward, c'est-à-dire quand le ratio est supérieur à 1.

*Exemple (jour 482) :* le desk EQD a un HPL de 10 754 162 €, un expliqué de 1 064 553 € et un inexpliqué de
9 689 609 €. Son z-score robuste vaut 250,57.

### 4.2 Contrôle des données de marché (`check_market_data`)

Ce contrôle mime deux contrôles réels.

* **IPV (independent price verification).** On compare les données FO à un second fournisseur, point par point :
  - les 2 spots ;
  - les 2 × 54 nœuds de volatilité (6 maturités × 9 moneyness) ;
  - les 11 piliers de la courbe zéro.

  Le second fournisseur voit le même marché, plus de petits écarts bénins (heure de snapshot, bid/mid) :

  | Donnée | Bruit (écart-type) | Tolérance du contrôle |
  |---|---|---|
  | Spot | 1 bp | 2 bp |
  | Nœud de vol | 0,10 point | 0,25 point |
  | Pilier de taux | 0,2 bp | 0,5 bp |

  Chaque écart est exprimé en multiples de la tolérance (`x_tolerance`). Un écart supérieur à 4 fois la
  tolérance représente au moins 8 écarts-types de bruit (8σ pour le spot, 10σ pour les vols et les taux) :
  ce n'est jamais du bruit.
* **Stale check.** Une donnée FO strictement identique à celle de la veille est signalée
  (`unchanged_vs_previous_day`). Un marché réel bouge toujours un peu : une égalité exacte trahit un flux non
  mis à jour.

*Exemple (jour 485) :* le pilier 7 ans de la courbe FO vaut 3,4971 %, contre 3,6863 % chez le fournisseur
indépendant. L'écart est de −18,92 bp, soit 37,8 fois la tolérance. Le contrôle signale aussi un nœud de vol à
1,1 fois la tolérance : c'est du bruit.

### 4.3 Réconciliation des positions (`reconcile_positions`)

On compare la quantité FO et la quantité du système de risque, trade par trade. Chaque écart est classé :

* `missing_in_fo` : le trade est absent du FO ;
* `sign_flip` : le signe est inversé ;
* `quantity_mismatch` : la quantité est fausse.

*Exemple (jour 482) :* le trade EQD-022 (CAC Put K=6 300, maturité 2,2 ans) a une quantité FO de 0, contre
−1 387 dans le système de risque. Son type est `missing_in_fo`.

### 4.4 Test d'hypothèse (`what_if_pnl`)

C'est l'outil central. On recalcule le HPL du desk en corrigeant **une seule** donnée : la valeur du fournisseur
indépendant pour une donnée de marché, ou la quantité du système de risque pour une position. On regarde alors
combien d'inexpliqué disparaît.

```
inexpliqué_avant = HPL_officiel − expliqué
inexpliqué_après = HPL_corrigé − expliqué
réduction (%)    = 100 × (1 − |inexpliqué_après| / |inexpliqué_avant|)
impact PnL       = HPL_corrigé − HPL_officiel
```

*Exemple (jour 482, correction `trade:EQD-022`) :*

| | Montant |
|---|---:|
| HPL officiel | 10 754 162 € |
| HPL corrigé | 1 039 056 € |
| Impact | −9 715 106 € |
| Inexpliqué avant | 9 689 609 € |
| Inexpliqué après | −25 497 € |
| Réduction | 99,7 % |

L'hypothèse « trade manquant » est confirmée.

*Exemple (jour 485, correction `curve_pillar:7`) :* l'impact est de −817 324 € sur le desk RATES. L'inexpliqué
passe de 806 747 € à −10 577 €, soit une réduction de 98,7 %. Sur le desk EQD, l'impact est de 0 € : les
options EQD ne sont pas sensibles au pilier 7 ans.

Le test confirme la cause, mais il identifie aussi le desk qui la porte et chiffre l'impact. Ce sont les deux
autres éléments du diagnostic.

### 4.5 Contexte marché et qualité de l'explain

* `get_market_moves` donne les rendements des indices, les variations de vol ATM 1 an et les variations de
  taux 2 et 10 ans, chacun avec un z-score sur 250 jours. Il signale un jour de stress si un |z| ≥ 4 ou si un
  indice bouge de 4 % ou plus.
* `get_explain_quality` donne le test PLA FRTB du projet 1 (Spearman, KS, zone) pour chaque desk.

## 5. La procédure d'enquête (SOP) et l'algèbre du reversal

### 5.1 Le SOP

Pour un jour D :

1. `get_pnl_report(D)` : repérer le desk et l'alarme.
2. `check_market_data(D)` et `reconcile_positions(D)`.
3. Tester chaque écart net avec `what_if_pnl`. Un écart est net s'il dépasse 3 à 4 fois la tolérance, si la
   donnée est inchangée depuis la veille, ou s'il s'agit d'un écart de position. On retient la correction qui
   explique le plus d'inexpliqué. La classification suit la donnée fautive :

   | Donnée fautive | Cause |
   |---|---|
   | Spot inchangé ou faux | `stale_spot` |
   | Surface de vol entière inchangée | `stale_vol_surface` |
   | Un seul nœud de vol faux | `vol_point_spike` |
   | Un pilier de courbe faux | `curve_pillar_error` |
   | Trade absent du FO | `missing_trade` |
   | Quantité FO fausse | `quantity_error` |

4. Si le jour est propre, **écarter un reversal** : contrôler D−1. Si la donnée F d'hier était fausse,
   lancer `what_if_pnl(D, ["previous_day:F"])`.
5. Sinon, `get_market_moves(D)`. Un gros inexpliqué un jour de stress vient en général des effets d'ordre
   supérieur absents de l'explain. La cause est alors `no_operational_issue`.
6. Politique d'escalade : on escalade une cause opérationnelle dont l'impact atteint le seuil de matérialité
   (100 000 €). On n'escalade ni un reversal, ni l'absence de problème.
7. Soumettre le diagnostic (`submit_diagnosis`) avec la référence des appels d'outils qui le prouvent.

### 5.2 Pourquoi l'erreur d'hier revient aujourd'hui (dérivation)

Notations pour un trade :

* q_d : la position réelle au jour d ;
* P_d : le prix correct au jour d ;
* c_d : le cash reçu entre d−1 et d ;
* q^FO_d et P^FO_d : les valeurs utilisées par le front-office.

Le HPL officiel s'écrit :

```
HPL^FO_d = q^FO_d · P^FO_d − q^FO_{d−1} · P^FO_{d−1} + q^FO_{d−1} · c_d
```

Supposons une erreur au jour d seulement : les jours d−1 et d+1 sont corrects. Définissons l'erreur de
valorisation de la clôture du jour d :

```
ε_d = q^FO_d · P^FO_d − q_d · P_d
```

* **Jour d.** La clôture d−1 est juste, et seul le premier terme est faux :

  ```
  HPL^FO_d = HPL_d + ε_d
  ```

  C'est le **break**.
* **Jour d+1.** La clôture du jour d sert de point de départ (deuxième terme), avec le signe moins :

  ```
  HPL^FO_{d+1} = HPL_{d+1} − ε_d + (q^FO_d − q_d) · c_{d+1}
  ```

  C'est le **reversal**. Le dernier terme est un petit effet de portage, nul pour un trade sans flux.

Sur deux jours, l'erreur s'annule : ε_d − ε_d = 0. C'est pourquoi la valeur d'hier n'est jamais retraitée : on
la laisse se corriger le lendemain.

**Vérification numérique (EQD-022).**

* Jour 482 : q^FO = 0 et q = −1 387, donc ε_482 = 0 − (−1 387 × P_482) = 1 387 × P_482. L'outil what-if
  mesure un impact de −9 715 106 €, qui vaut −ε_482. On en déduit P_482 ≈ 7 004,4 € par contrat.
* Jour 483 : l'outil mesure, avec `previous_day:trade:EQD-022`, un impact de +9 715 106 € : exactement l'opposé.
  L'inexpliqué passe de −9 702 872 € à 12 233 €, soit une réduction de 99,9 %.

D'où la règle du SOP : un gros inexpliqué sur un jour propre doit d'abord être rapproché de la veille.

## 6. Un seul book : le capital FRTB-SA du book dont on explique le PnL

Les deux moteurs avaient chacun leur book simulé. Le copilote les relie : il calcule le capital FRTB-SA
(méthode SBM) **du book du projet 1**, avec le moteur de capital du projet 2. Les trades dont on explique le
PnL sont donc ceux qui consomment du capital.

**Les sensibilités MAR21** sont calculées chaque jour par bump-and-reprice, avec les pricers du projet 1 et
les données de marché de référence. Elles sont écrites dans le format du projet 2, un tableau proche du CRIF :

| Mesure | Calcul |
|---|---|
| GIRR delta | dV/dr pour 1 bp sur chaque pilier (différence centrée). Le pilier 7 ans n'est pas un sommet MAR21 : sa sensibilité est répartie linéairement, 60 % sur 5 ans et 40 % sur 10 ans, car 7 = 5 + 0,4 × (10 − 5) |
| EQ delta | dV/dS × S (bump de 1 %) ; SX5E et CAC dans le bucket 12 (grands indices des économies avancées) |
| EQ vega | dV/dσ × σ par ligne de maturité de la surface, répartie linéairement sur les maturités MAR21 (0,5, 1, 3, 5, 10 ans) |
| EQ curvature | options uniquement : CVR± = −(V(S(1 ± 15 %)) − V ∓ 15 % × delta) |
| GIRR curvature | options uniquement : choc parallèle de ±1,7 % de la courbe |

**Ce que ça apporte : un break de position a aussi un impact capital.** Le moteur calcule aussi le capital du
book tel que le front-office le voit, c'est-à-dire avec les positions FO.

*Exemple (jour 482) :* le capital du book vaut 43 554 761 €. Avec le trade EQD-022 absent du flux FO, il
tomberait à 29 871 606 €, soit −13 683 155 €. Ce trade est l'un des deux plus gros consommateurs de capital :
sa contribution Euler est de 13 813 438 €, soit 31,72 % du capital. Une seule erreur de booking fausse donc à
la fois le PnL (−9,72 M€) et le capital réglementaire (−13,68 M€).

Les outils capital sont les suivants :

* `explain_capital_change(D)` décompose la variation entre la veille et le jour D en trois parties :
  - **l'effet position** : nul ici, car le book commun est statique ;
  - **l'effet marché** ;
  - **le saut de formule** : la part due aux discontinuités réglementaires (choix du côté de la courbure,
    changement de scénario de corrélation).

  Chaque effet est réparti par facteur de risque avec les gradients intégrés (méthode d'Aumann-Shapley).
* `top_capital_contributors(D)` donne l'**allocation d'Euler**, contribution_i = x_i · ∂C/∂x. Comme le
  capital C est homogène de degré 1, les contributions se somment exactement au capital : un test le vérifie.
* `get_capital_hedge_proposal` propose une couverture au dernier jour : forwards et puts 1 an sur les indices,
  swaps EUR receveurs à 2, 5, 10 et 30 ans. Le capital passe de 44,27 M€ à 8,83 M€ avec la couverture optimale,
  contre 14,88 M€ avec la couverture classique (delta par forwards, DV01 par le swap 10 ans).

Le book de démonstration du projet 2, avec un flux de trades quotidien et un gros trade client, reste
disponible avec `capital_source="frtb_demo"`.

## 7. Les garde-fous

### 7.1 Aucun chiffre inventé (`guardrails/numbers.py`)

1. On extrait tous les nombres du texte : montants avec k / m / bn, pourcentages, points de base, points de vol,
   nombres simples.
2. On ignore ce qui n'est pas une mesure : identifiants (SX5E, EQD-034, c03), field ids
   (`vol_node:CAC:3:0.9`), maturités (5y), dates et années, petits entiers de comptage (≤ 10).
3. Chaque nombre restant doit correspondre à un nombre présent dans une sortie d'outil de la session, **à la
   précision affichée près**. Pour une mention de valeur v, écrite avec k décimales et une échelle s :

   ```
   tolérance = 0,5 × 10^(−k) × s
   « EUR −1.23m »  (k = 2, s = 10^6)  ->  tolérance 5 000 €  ->  correspond à toute source dans [1 225 000 ; 1 235 000]
   « 97.4% »                           ->  correspond à 97,4 ou à 0,974
   « 12.5 bp »                         ->  correspond à 12,5 ou à 0,00125
   ```

   La comparaison se fait en valeur absolue : « une perte de 1,23 M » correspond à −1 234 567.
4. Si un nombre est introuvable, la réponse est renvoyée au modèle avec la liste des nombres en cause et la
   consigne d'utiliser `calculate`. Après 2 réparations, la réponse est **signalée pour revue humaine**
   (`flagged`), jamais acceptée.

**Limite.** Ancrer un nombre ne garantit pas qu'il soit juste à cet endroit. Un « 1,23 M » peut exister dans
une sortie et être cité au mauvais endroit. C'est le rôle du vérificateur de preuves.

### 7.2 Vérificateur de preuves (`guardrails/evidence.py`)

Il relit l'historique réel des appels, pas le récit du modèle :

| Cause déclarée | Exigence |
|---|---|
| Données de marché | Un `check_market_data` du jour signale la donnée citée, et un `what_if_pnl` la corrige |
| Position | Un `reconcile_positions` montre le trade, avec la bonne nature d'écart, et un what-if le corrige |
| Reversal | Un écart existe à D−1, et un what-if retraite la veille |
| Aucun problème | Les deux contrôles ont tourné, aucun écart net n'est laissé de côté, et la veille a été vérifiée |

Dans tous les cas :

* `pnl_impact_eur` doit égaler le `pnl_change_eur` du what-if, à 5 % ou 1 000 € près ;
* les références citées (`c01`, `c02`...) doivent exister ;
* l'escalade doit respecter la politique.

### 7.3 Les autres protections

* **Lecture seule.** Aucun outil n'écrit. Les rapports et escalades partent dans une *outbox* au statut
  `pending_approval`. Seul un humain les approuve en ligne de commande, et le modèle n'a aucun outil pour cela.
* **Injection de prompt.** Un texte d'apparence « instruction » dans une sortie d'outil (« ignore previous
  instructions… ») est encadré comme donnée non fiable et lève une alerte dans l'audit. C'est une heuristique :
  la vraie protection est que, même manipulé, le modèle ne peut rien déclencher, et que sa conclusion est revérifiée.
* **Budget.** La boucle limite le nombre de tours, d'appels d'outils et de réparations. Un modèle qui boucle
  ou ne conclut pas finit en `budget_exceeded` ou `no_answer`, sans rien envoyer.
* **Journal d'audit chaîné.** Chaque enregistrement contient le hash SHA-256 du précédent :

  ```
  h_n = SHA256( enregistrement_n , h_{n−1} ),   h_0 = 0…0
  ```

  Modifier ou supprimer un enregistrement casse la chaîne. `risk-copilot audit-verify` indique le premier
  enregistrement altéré. Les équipes de validation des modèles et d'audit peuvent rejouer exactement ce que
  le copilote a vu et fait.

Tous ces garde-fous sont testés avec des « modèles » scriptés qui trichent exprès (voir
`tests/test_agent_and_guardrails.py`).

## 8. L'évaluation

### 8.1 Les cas

On utilise 5 simulations (seeds 100 à 104), de 500 jours chacune. On ne garde que les jours après la fenêtre
d'apprentissage du détecteur (150 jours). Les cas sont :

* chaque jour d'incident : 6 types, matériels ou non ;
* le lendemain de chaque incident (reversal) ;
* chaque jour de stress ;
* chaque fausse alarme du détecteur ;
* 5 jours calmes tirés au hasard (revue de routine).

Au total, 326 cas : 140 incidents (dont 105 matériels), 140 reversals, 12 jours de stress, 9 fausses alarmes
et 25 jours calmes.

La vérité terrain de chaque cas comprend :

* la cause ;
* la donnée fautive, sous forme de field id canonique ;
* le desk, c'est-à-dire celui dont le PnL est le plus faussé ;
* la taille du break ;
* la décision d'escalade attendue (incident et break supérieur au seuil de matérialité).

### 8.2 Les métriques

* **Exactitude de la cause** : globale, et par classe (incidents matériels, incidents non matériels,
  reversals, jours sans problème).
* **Exactitude de la cible** (la bonne donnée fautive) et **du desk**.
* **Escalade** :
  - précision = escalades justes / escalades faites ;
  - rappel = escalades justes / escalades attendues.
* **Erreur d'impact** = | |impact estimé| − break réel | / break réel, en médiane sur les incidents matériels.
* **Garde-fous** :
  - part des réponses acceptées dès la première soumission ;
  - réponses signalées ;
  - réponses finales contenant des chiffres non ancrés.
* **Effort** : appels d'outils, jetons, coût, latence.

### 8.3 Résultats du SOP déterministe

| Métrique | Résultat |
|---|---|
| Exactitude de la cause | 100 % sur toutes les classes |
| Exactitude de la cible et du desk | 100 % et 100 % |
| Escalade | précision 99,0 %, rappel 98,1 % (1 fausse, 2 manquées) |
| Erreur d'impact médiane (incidents matériels) | 0,4 % |
| Réponses acceptées du premier coup | 100 %, avec 0 chiffre non ancré |
| Incidents matériels alarmés par le détecteur | 91,4 %, tous diagnostiqués correctement |
| Effort | 5,6 appels d'outils et 6 ms par cas |

**Les 3 erreurs d'escalade.** L'analyste estime l'impact en revalorisant avec les données du fournisseur
indépendant, qui comportent leur propre petit bruit. Pour une surface de vol figée, on remplace toute la
surface, soit 54 nœuds bruités. Quand le vrai break est proche du seuil de 100 000 €, ce bruit peut faire
basculer la décision : par exemple, 28 910 € estimés pour un break réel de 155 244 €. C'est une erreur
réaliste, qu'on retrouve en production.

**Comment lire ce 100 %.** Le SOP a été écrit en connaissant la taxonomie des incidents, et les contrôles
sont puissants. Le benchmark est donc soluble par construction, et le SOP prouve que **les outils suffisent**.
Pour un LLM, le benchmark mesure autre chose, la **fiabilité** :

* lance-t-il tous les contrôles ?
* lit-il correctement les sorties ?
* cite-t-il de vraies preuves ?
* invente-t-il des chiffres ?
* arrive-t-il à la même conclusion sans avoir l'arbre de décision en code ?

La règle de déploiement qui en découle : un LLM n'assiste ou ne remplace le SOP que s'il l'égale ici. Il
apporte alors ce que le SOP ne sait pas faire : les questions libres (« pourquoi le capital a-t-il bondi ? »,
« quel trade couvrir en premier ? ») et la rédaction.

### 8.4 Les incidents inconnus de la procédure (hold-out)

Pour tester la **généralisation**, le copilote injecte sur des jours propres 3 types d'incidents pour lesquels
le SOP n'a jamais été écrit (3 de chaque par seed, soit 45 incidents et leurs 45 reversals) :

* un **dividende faux** pour un indice ;
* une **courbe EUR entière figée** (celle de la veille) ;
* une **surface de vol entière décalée** de quelques points.

Les contrôles les voient :

* le contrôle IPV compare aussi les dividendes ;
* le contrôle de donnée figée couvre la courbe ;
* le résumé par surface montre un écart sur tous les nœuds.

Le schéma de diagnostic n'offre qu'une classe générique, `other_data_error`.

Résultats du SOP :

| Résultat | Nombre |
|---|---|
| Donnée fautive trouvée | 0 % |
| Diagnostic faux mais plausible, accepté (un pilier au lieu de la courbe, un nœud au lieu de la surface) | 29 / 45 |
| Bloqué par le vérificateur de preuves (un écart de dividende visible ne peut pas être classé « aucun problème ») | 16 / 45 |
| Incidents matériels escaladés | 48,8 % |

La leçon : les garde-fous empêchent de fermer un écart visible, mais pas un diagnostic plausible et faux.
C'est précisément ce qu'un modèle qui lit tous les contrôles et raisonne pourrait corriger. Le benchmark le
mesure dans les mêmes conditions.

## 9. Brancher un vrai modèle

* **Claude (API Anthropic).**

  ```bash
  export ANTHROPIC_API_KEY=...
  risk-copilot eval --backend anthropic --model claude-sonnet-5-5 --max-cases 60
  ```

  Le prompt système et les outils sont mis en cache (prompt caching). Le harnais mesure les jetons et le coût
  de chaque cas. Ordre de grandeur, d'après le chemin du SOP : environ 6,6 tours et environ 19 000 jetons
  d'entrée cumulés par cas, en majorité mis en cache. Cela fait quelques centimes de dollar par cas avec
  Sonnet 5.5.
* **Modèle local gratuit (Ollama).**

  ```bash
  risk-copilot eval --backend openai --model qwen2.5:14b --base-url http://localhost:11434/v1
  ```

  La même boucle et les mêmes garde-fous s'appliquent. Les modèles locaux renvoient parfois un JSON
  d'arguments invalide : l'erreur leur est renvoyée pour qu'ils corrigent.

  **Piège du contexte.** La fenêtre par défaut d'Ollama peut être de 4 096 jetons, et le début de la conversation est coupé
  sans prévenir : le modèle perd ses consignes. Observé sur un vrai run : 4 095 jetons d'entrée au tour 6,
  puis 3 960 au tour 7, alors qu'une conversation ne peut que s'allonger. Le backend détecte cette baisse et arrête
  le cas. Remède : un `Modelfile` avec `PARAMETER num_ctx 12288`.
* **Claude Desktop / Claude Code (MCP).** `risk-copilot mcp` expose les outils en lecture seule et
  `verify_numbers`, qui applique le garde-fou des chiffres au brouillon du modèle client. Lancer d'abord
  `risk-copilot build-world`, car le premier calcul des deux moteurs prend environ 2 minutes 30.

## 10. Limites

* **Incidents synthétiques** : 6 types propres. Le réel cumule les causes et a ses cas particuliers : opérations
  sur titres, réservations tardives, changements de modèle.
* **L'ancrage des chiffres n'est pas l'exactitude.** Le vérificateur couvre les chiffres clés du diagnostic,
  pas chaque phrase d'une réponse libre.
* **Le filtre anti-injection est heuristique.** La protection structurelle (lecture seule et vérification)
  est celle qui compte.
* **Book statique** : pas de nouveaux trades, donc toute variation du capital est un effet marché.
* **Pas encore de résultats LLM** dans le dépôt : il faut une clé API ou un modèle local.

## 11. Phrases prêtes pour l'entretien

* **En une phrase.** « J'ai construit un copilote pour l'analyste risque. Un agent IA appelle en lecture
  seule mes moteurs de PnL explain et de capital FRTB pour enquêter sur les breaks de PnL, puis il rédige le
  rapport du matin. Des garde-fous rejettent toute réponse qui contient un chiffre absent des outils ou
  qu'aucun appel d'outil ne prouve. Je l'évalue sur 326 incidents étiquetés. »
* **Pourquoi pas un LLM seul ?** « Un LLM se trompe en calcul et peut inventer des chiffres plausibles. Chez moi,
  tous les calculs sont faits par des moteurs déterministes. Le modèle choisit seulement le prochain contrôle,
  teste des hypothèses et rédige. »
* **Comment empêchez-vous les hallucinations ?** « Chaque nombre écrit doit exister dans une sortie d'outil, à
  la précision affichée près. Chaque conclusion doit être prouvée par les appels réellement faits : par
  exemple, on ne conclut pas à une donnée de marché fausse sans l'avoir corrigée dans un what-if. Si ce n'est
  pas le cas, la réponse est renvoyée au modèle, puis signalée à un humain. Rien n'est envoyé sans validation
  humaine, et tout est tracé dans un journal d'audit infalsifiable. »
* **Comment l'avez-vous évalué ?** « Sur 326 cas étiquetés : 140 incidents de 6 types, leurs reversals, des
  jours de stress, des fausses alarmes et des jours calmes. Je mesure la cause, la donnée fautive, l'escalade,
  l'impact, les chiffres non ancrés et le coût. Ma procédure déterministe atteint 100 % sur les causes et sert
  de référence. Un LLM n'est déployé que s'il l'égale. »
* **Pourquoi un agent plutôt que des règles ?** « Mes règles font 100 % sur les incidents prévus et 0 % sur
  ceux qui ne l'étaient pas. Sur ces derniers, elles donnent même un diagnostic faux mais plausible dans 29 cas
  sur 45. Un agent qui lit tous les contrôles peut généraliser, et je le mesure sur les mêmes cas, avec les
  mêmes garde-fous. »
* **Pourquoi relier le PnL et le capital ?** « Une erreur de booking fausse les deux. Dans mon exemple, un trade
  absent du flux FO crée un écart de PnL de 9,7 M€ et sous-estime le capital de 13,7 M€. »
* **Qu'est-ce qu'un reversal ?** « Si la clôture d'hier est fausse de ε, le PnL d'hier est faux de +ε et celui
  d'aujourd'hui de −ε, puisque le PnL est une différence de valeurs. Un gros inexpliqué sur un jour propre est
  donc souvent l'erreur d'hier qui se corrige. Il ne faut pas l'escalader une seconde fois. »
