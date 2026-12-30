# KubeOps-AI

Localisation de cause racine et surveillance en flux pour applications microservices, évaluées sur le benchmark public **RCAEval**.
Le système donne un **ensemble de suspects** à couverture contrôlée (prédiction conforme), propose un correctif borné, puis **laisse la décision à un humain**. Rien n'est appliqué à un cluster.

## Fonctionnement

```
Mesures -> Score E0 -> Prédiction conforme -> Codeur + Juge -> Décision humaine
```

| Étape | Rôle |
|---|---|
| Score E0 | Écart médian post/pré-injection, normalisé par une dispersion robuste (1,4826 x MAD, repli IQR/1,349), plafonné à 100. Le score d'un service est la moyenne de ses 3 meilleures métriques. Non appris. |
| Prédiction conforme | Ensemble de suspects aux niveaux 90, 95 et 99 %. |
| Codeur | Rédige un correctif YAML (LLM local via Ollama, ou règles fixes sans Ollama). |
| Juge | Refuse tout patch hors réplicas, CPU et mémoire du service suspecté. |
| Décision | Patch proposé (1 suspect, patch valide), diagnostic sans patch (1 suspect, patch refusé), ou escalade vers un humain (plusieurs suspects). |
| Monitoring (E5) | Rejeu d'un flux de mesures, détection d'alerte, puis chaîne de diagnostic. Chaque décision humaine est journalisée. |

## Installation

Python 3.11 recommandé.

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Données

Les données RCAEval ne sont pas versionnées. Télécharge-les depuis le dépôt officiel de RCAEval et place-les dans `data/external/RCAEval/` (dossiers `re2ob_*`, `re2ss_*`, `re2tt_*`).

### LLM (optionnel)

Installe [Ollama](https://ollama.com), puis :

```powershell
ollama pull llama3.1:8b
```

Sans Ollama, l'application utilise des règles fixes pour rédiger le correctif.

## Lancer l'application

```powershell
python app_monitor.py
```

Ouvre http://127.0.0.1:7860.

| Onglet | Contenu |
|---|---|
| Accueil | Présentation et navigation |
| Monitoring live | Rejeu d'un flux, détection, ensemble de suspects, correctif, décision humaine |
| Historique et décisions | Alertes passées et décisions journalisées |
| Performance mesurée | Moniteur v1 contre v2 sur les répétitions de test |
| Diagnostic manuel | Incident RCAEval au choix : Studio d'agents, schéma du problème, Copilot, rapport PDF |

## Tests

```powershell
python -m pytest -q
```

## Résultats (RCAEval, 268 scénarios éligibles sur 270)

Deux séries tronquées (`re2ob_checkoutservice_cpu_2` et `re2ob_checkoutservice_mem_2`) sont exclues, sans imputation et sans modification des fichiers bruts.

Score E0, version stabilisée : **89,55 % Top-1**, 97,01 % Top-3, MRR 0,9343.

Prédiction conforme :

| Niveau visé | Couverture mesurée | Un seul suspect | Correct quand seul |
|---|---|---|---|
| 90 % | 91,0 % | 95,6 % | 91,2 % |
| 95 % | 95,2 % | 65,8 % | 95,7 % |
| 99 % | 99,3 % | 19,3 % | 99,6 % |

## Limites

- La couverture conforme est une **moyenne** : elle tombe sous la cible pour les pannes `delay` et `loss` aux niveaux 90 et 95 %.
- Les répétitions d'un même scénario ne sont pas totalement indépendantes.
- Le moniteur E5 est calibré et testé sur les mêmes couples service/panne : sa couverture est probablement optimiste. Les règles de persistance (1, 3, 5 dépassements consécutifs) et les fausses alertes avant injection restent à évaluer.
- Aucune validation sur un vrai cluster Kubernetes : le système propose, l'humain décide.

## Structure

```
app_monitor.py         entrée principale : appli complète (accueil, monitoring, diagnostic)
app.py, cli.py, run.py autres points d entrée
kubeops/               coeur : agents, graphe, LLM, patch, pipeline, monitor, assistant
ui/                    interface Gradio : thème, accueil, diagnostic manuel, Copilot
monitoring/            moteur de surveillance en flux et son évaluation
reports/               génération des rapports PDF
rca/                   chaîne RCAEval et chargeur de données
scripts/               audits et validations (python -m scripts.nom)
experiments/rcaeval/   scripts d expériences et sorties
gnn/ common/ finetune/ notebooks/ analysis/ audit/ docs/ data/ results/ tests/
```

<img width="1546" height="910" alt="image" src="https://github.com/user-attachments/assets/9c46a6de-322d-4b05-a003-47c40d0706fa" />
<img width="1506" height="912" alt="image" src="https://github.com/user-attachments/assets/b2179aeb-7ff3-4f6c-b254-5657768e2bf0" />
<img width="1549" height="1030" alt="image" src="https://github.com/user-attachments/assets/b55ea7c2-1394-4ae0-a22b-ded30e4192e9" />




## Référence

RCAEval : benchmark public d'analyse de cause racine pour microservices. Cite la publication officielle du benchmark.
