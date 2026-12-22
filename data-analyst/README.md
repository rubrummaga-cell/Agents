# data-analyst

Agent analyste de données conversationnel (Agents SDK Mistral), déployé sur Mistral Cloud.

Vous donnez un lien vers un fichier CSV dans votre Google Drive ou votre OneDrive, puis vous posez
vos questions en langage naturel (en français). L'agent télécharge le fichier avec **votre
connexion** (connecteurs `google_drive_mcp` et `sharepoint_mcp`), puis répond uniquement avec des
chiffres calculés par des outils fixes en Python (pandas).

## Outils fixes

| Outil | Rôle |
| --- | --- |
| `load_csv` | Charge le texte CSV téléchargé comme dataset de la session |
| `describe_columns` | Décrit chaque colonne : type, valeurs manquantes, stats numériques ou top valeurs |
| `filter_rows` | Compte les lignes correspondant à des filtres et en montre un aperçu |
| `aggregate_by` | Groupe et agrège (somme, moyenne, médiane, compte, min, max, écart-type, nunique) avec filtres optionnels |
| `alphagenome_list_conditions` | Liste les tissus et types cellulaires que l'API AlphaGenome peut prédire |
| `alphagenome_score_variant` | Score l'effet régulateur d'une variante génétique avec AlphaGenome (usage non commercial) |
| `alphafold_get_structure` | Structure AlphaFold pré-calculée d'une protéine UniProt : pLDDT, confiance, liens PDB/CIF (gratuit, sans clé) |
| `uniprot_get_protein` | Annotations UniProt : fonction, localisation, gènes, maladies liées |
| `pdb_get_entry` | Structure expérimentale RCSB PDB : méthode, résolution, dépôt |
| `pubmed_search` | Recherche PubMed : articles, revues, dates (cite les PMID) |
| `ensembl_get_gene` | Fiche Ensembl d'un gène : ID, description, position |
| `opentargets_get_diseases` | Maladies associées à une cible médicamenteuse, avec scores de preuve |
| `chembl_get_molecule` | Molécule ChEMBL : formule, poids, règle des 5, phases |
| `clinicaltrials_search` | Essais cliniques ClinicalTrials.gov : statut, phase, conditions |

Aucune exécution de code arbitraire sur les données : pas de sandbox, et les instructions de
l'agent interdisent tout calcul qui ne vient pas d'un outil.

## AlphaGenome

Les outils `alphagenome_*` utilisent le package Python
[`alphagenome`](https://github.com/google-deepmind/alphagenome) (Google DeepMind, gratuit pour un
usage non commercial). Pour les activer :

1. Obtenez une clé API gratuite sur [deepmind.google.com/science/alphagenome/api](https://deepmind.google.com/science/alphagenome/api) (connexion Google + conditions non commerciales).
2. Créez un secret d'espace de travail nommé `alpha-genome-api-key` dans Studio : https://console.mistral.ai/secrets
3. Déployez avec la liaison de secret :

```bash
mistral agents deploy data-analyst \
  --secret-binding ALPHA_GENOME_API_KEY=secret:workspace:alpha-genome-api-key
```

Sans clé, l'agent répond que l'outil n'est pas disponible et le reste de l'analyse de CSV
fonctionne normalement.

## Interaction

- Dans Vibe : ouvrez l'agent déployé depuis son lien Vibe Code Web, collez le lien du CSV, posez
  vos questions. Les questions de suivi se font dans la même conversation : le fichier et le
  contexte sont mémorisés par la session.
- En ligne de commande : `mistral agents chat data-analyst`.

## Utilisation locale (sans déploiement, plan gratuit)

Le déploiement géré nécessite un forfait pay-as-you-go ou Enterprise. Sans lui, l'agent tourne
localement avec les mêmes outils :

```bash
git clone https://github.com/rubrummaga-cell/Agents
cd Agent-Maths/data-analyst
uv sync
echo 'MISTRAL_API_KEY=<votre-clé>' > .env
uv run --env-file .env agents chat
```

Puis collez le lien du CSV et posez vos questions ; `Ctrl+D` ou `/exit` pour quitter. La mémoire
de conversation vaut pour la durée du chat : une nouvelle session repart de zéro. Connectez
Google Drive / OneDrive dans Studio (https://console.mistral.ai/build/connectors) pour que
l'agent puisse télécharger vos fichiers avec votre compte.

## Développement

```bash
uv run --env-file .env mistral agents chat        # chat local
uv run --env-file .env python main.py             # test programmatique
```

## Déploiement

```bash
git push
mistral agents deploy
```

La session d'un agent déployé est durable : elle survit aux redémarrages et est stockée par
Mistral (durée par défaut : 24 h).

## Cerveau : Gemini, Mistral ou Gemma locale

L'agent a un cerveau par tour, choisi par la variable `AGENT_BRAIN` du `.env` :

| `AGENT_BRAIN` | Modèle | Ce qu'il faut dans le `.env` |
| --- | --- | --- |
| `gemini` | ⚠️ **Compatibilité incertaine** : les modèles Gemini 3.x exigent un `thought_signature` que le SDK ne transmet pas via l'endpoint OpenAI → les appels d'outils échouent (HTTP 400). Dernière piste : `GEMINI_MODEL=gemini-2.0-flash`. Préférer `mistral` ou `qwen3` | `GEMINI_API_KEY=votre-clé` (aistudio.google.com) |
| `mistral` | `mistral-medium-latest` | `MISTRAL_API_KEY=votre-clé` |
| `gemma` | `gemma3:12b` en local via Ollama | Ollama lancé + `ollama pull gemma3:12b` ; optionnels : `GEMMA_MODEL`, `OLLAMA_BASE_URL` |
| `gemma-qat` | `gemma3:12b-it-qat` en local (QAT : ~2x moins de mémoire à qualité quasi identique) | `ollama pull gemma3:12b-it-qat` ; optionnel : `GEMMA_QAT_MODEL` |
| `medgemma` | `medgemma:4b-it-q4_K_M` — **ne supporte pas les outils (function calling) : inutilisable comme cerveau de cet agent** (HTTP 400 d'Ollama). Modèle de complétion médicale uniquement | Ne pas utiliser avec cet agent ; `ollama rm medgemma:4b-it-q4_K_M` pour récupérer 3,3 Go |
| `qwen3` | `qwen3:8b` en local (bon rapport qualité/vitesse, supporte les outils) | `ollama pull qwen3:8b` ; optionnel : `QWEN3_MODEL` |
| `deepseek-r1` | `deepseek-r1:8b` en local (raisonne pas à pas, très lent sur CPU : il « pense » beaucoup) | `ollama pull deepseek-r1:8b` ; optionnel : `DEEPSEEK_MODEL` |
| `llama3.3` | `llama3.3:70b` — **~40 Go de RAM requis, irréaliste sans GPU puissant** | `ollama pull llama3.3` ; optionnel : `LLAMA_MODEL` |
| `ollama` | n'importe quel modèle Ollama local (ex. `gemma4:12b` déjà présent sur votre machine) | `ollama pull <modele>` + `OLLAMA_MODEL=<modele>` dans le `.env` |

Le repli est manuel mais instantané : changez `AGENT_BRAIN` dans le `.env` et relancez. En cas de
429 ponctuel, le SDK retente automatiquement 5 fois avant d'échouer. Les modèles se règlent avec
`GEMINI_MODEL` / `GEMMA_MODEL`.

Installer le cerveau local Gemma :

```bash
# https://ollama.com/download puis :
ollama pull gemma3:12b
```

Attention : les petits modèles locaux sont moins fiables pour appeler les outils — si Gemma
répond sans appeler d'outil, remontez de taille (12b minimum, 27b si votre machine le permet).

## Sous-agent local : Mistral + Qwen en même temps

Avec `AGENT_BRAIN=mistral`, l'agent embarque automatiquement un **sous-agent local**
(`assistant-local`) qui tourne sur Qwen 3 via Ollama. Dans le même chat, le cerveau principal
(Mistral) peut déléguer certaines demandes au sous-agent — second avis, reformulation, questions
simples — sans consommer votre quota Mistral. Vous ne voyez pas la différence : vous posez une
question, l'agent décide seul qui répond.

Prérequis (une seule fois) :

```bash
ollama pull qwen3:8b
```

Variables du `.env` :

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `LOCAL_SUBAGENT` | `on` si le cerveau est `mistral`, sinon `off` | `off` pour désactiver le sous-agent |
| `LOCAL_SUBAGENT_MODEL` | `qwen3:8b` | Tout modèle Ollama local (ex. `gemma4:12b`) |

Notes : le sous-agent n'a pas accès aux outils ni aux fichiers — il ne fait que raisonner sur le
contexte transmis. Ollama doit être lancé au moment de la délégation ; sinon le tour principal
peut échouer : désactivez alors avec `LOCAL_SUBAGENT=off`. Les cerveaux locaux (`qwen3`, `gemma`,
etc.) n'activent pas le sous-agent par défaut (le cerveau est déjà gratuit).
