# Reformulation par LLM : choix du modèle et méthode

!!! warning "Statut : étude exploratoire (non implémenté)"
    Cette étape de post-traitement par LLM a été **étudiée et évaluée expérimentalement** dans le cadre du projet, mais **n'est pas implémentée** dans le pipeline actuel (`predict.py` / `server/app.py`). Elle documente les choix techniques retenus en vue d'une intégration ultérieure.

---

## 1. Rôle dans la chaîne de traduction

Cette étape intervient à la **fin de la chaîne de traduction**. Une fois les signes identifiés et associés à des mots par [`predict.py`](pipeline.md), le résultat obtenu est une succession de mots ordonnés selon la **syntaxe LSF**, qui ne respecte pas nécessairement la syntaxe du français.

Le rôle du **LLM (*Large Language Model*)** est alors de réorganiser ces éléments afin de produire une phrase cohérente, grammaticalement correcte et naturelle en français.

```mermaid
flowchart LR
    P["predict.py<br/>Reconnaissance des signes"] --> G["Succession de mots<br/>(syntaxe LSF)"]
    G -.-> LLM["LLM : Gemma-4-E2B-it<br/>(étudié, non implémenté)"]
    LLM -.-> FR["Phrase naturelle<br/>en français"]
```

---

## 2. Choix du modèle : `Gemma-4-E2B-it`

Le modèle retenu est **`Gemma-4-E2B-it`**, développé par **Google DeepMind**.

| Critère | Détail |
| :--- | :--- |
| **Modèle retenu** | `Gemma-4-E2B-it` (Google DeepMind) |
| **Licence / accès** | Open source |
| **Paramètres effectifs** | 2,3 milliards |
| **Empreinte mémoire** | ~3 Go pour une exécution complète |
| **Alternative écartée** | Versions plus volumineuses (ex. `E4B`) : performances potentiellement supérieures, mais besoins en ressources trop élevés au regard des contraintes du projet |

---

## 3. Conception du prompt : deux approches expérimentées

Une fois le modèle sélectionné, le travail a porté sur la **conception du prompt** afin d'obtenir les résultats les plus pertinents possible tout en limitant le temps d'exécution. Deux approches ont été expérimentées :

### Approche 1 — Explications grammaticales (*Prompt 1*)
La première approche consiste à fournir au modèle des **explications grammaticales sur la LSF**, notamment concernant l'ordre des mots et leur rôle dans la phrase. La **grammaire française** est ensuite présentée afin de guider le modèle dans la reformulation. La phrase finale est ainsi générée à partir de ces indications linguistiques.

### Approche 2 — Apprentissage par exemples (*Prompt 2*)
La seconde approche repose **uniquement sur des exemples**, sans explication grammaticale préalable. Le prompt contient plusieurs associations entre une succession de mots — similaire à celle obtenue en sortie de la première étape de traduction — et la phrase française correspondante. Le modèle doit alors s'appuyer sur ces exemples pour produire une reformulation correcte.

---

## 4. Évaluation comparative et méthode retenue

Afin de comparer les deux méthodes, plusieurs **phrases tests** ont été soumises au modèle. Les successions de mots utilisées lors des tests étaient différentes de celles présentes dans les prompts.

### Comparaison qualitative

Les résultats obtenus sont satisfaisants pour les deux approches, mais la **seconde approche donne globalement de meilleurs résultats**, notamment pour la formulation des **phrases interrogatives**.

L'exemple suivant illustre cette différence :

> **Entrée (mots issus de la LSF) :** `TOILETTES MOI CHERCHER S'IL VOUS PLAÎT`
>
> - **Prompt 1 (explications grammaticales) :** « Veuillez chercher les toilettes pour moi. »
> - **Prompt 2 (exemples) :** « Je cherche les toilettes, s'il vous plaît. »

La seconde formulation correspond davantage au sens attendu de la succession de mots initiale.

### Comparaison des performances

| Approche | Principe | Qualité de reformulation | Temps d'exécution moyen | Décision |
| :--- | :--- | :--- | :---: | :---: |
| **Prompt 1** | Explications grammaticales (LSF + français) | Satisfaisante, mais moins fidèle sur certains cas (ex. interrogatives) | **~3 s** | Écarté |
| **Prompt 2** | Exemples d'associations sans règles explicites | **Meilleure fidélité au sens initial** | **~1 s** | **Retenu** |

### Conclusion

Le **Prompt 2** a donc été retenu : il offre une **meilleure qualité de reformulation** tout en **réduisant significativement le temps de traitement** (~1 seconde contre ~3 secondes). Cette méthode, fondée sur des exemples plutôt que sur des explications grammaticales explicites, constitue ainsi le meilleur compromis pour le projet.

---

## 5. Perspective : sens inverse (Français → LSF)

!!! note "Validation linguistique requise"
    Le sens inverse (**français → LSF**) nécessiterait l'avis de **personnes signantes** afin de conclure à la bonne réécriture de la phrase ou non.
