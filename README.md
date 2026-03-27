# web-mining-kb-project
# Marvel Knowledge Graph — SPARQL-RAG

> Lab Session 6 — Web Mining & Semantics  
> Master 1 Intelligence Artificielle & Data Science  
> Auteurs : Ali DABALE ALI, Thom CHHUN

---

## Description

Pipeline de **Retrieval-Augmented Generation (RAG)** basé sur SPARQL et un LLM local (Ollama).  
Le système répond à des questions en langage naturel sur un Knowledge Graph Marvel RDF,
en générant et exécutant des requêtes SPARQL, puis en synthétisant les résultats.

---

## Prérequis

- Python ≥ 3.9
- [Ollama](https://ollama.com/) installé et lancé
- Le fichier `expanded_kb_step4.ttl` (Knowledge Graph Marvel, TD4)

---

## Installation

### 1. Installer les dépendances Python

```bash
pip install rdflib requests
```

### 2. Démarrer Ollama

```bash
ollama serve
```

### 3. Télécharger un modèle

```bash
ollama pull llama3.2:3b      # recommandé (rapide, léger)
# ou
ollama pull llama3.1:8b      # meilleure qualité SPARQL
# ou
ollama pull gemma:2b         # alternatif très léger
```

### 4. Vérifier qu'Ollama fonctionne

```bash
curl http://localhost:11434
# doit afficher : Ollama is running
```

---

## Structure des fichiers

```
rag-lab/
├── expanded_kb_step4.ttl     # Knowledge Graph Marvel (TD4) — 9 811 triplets
├── lab_rag_sparql_gen.py     # Script principal
├── README.md                 # Ce fichier
└── report.pdf                # Rapport final
```

---

## Utilisation

### Mode évaluation (7 questions automatiques)

```bash
python lab_rag_sparql_gen.py --model llama3.2:3b --eval
```

### Mode interactif

```bash
python lab_rag_sparql_gen.py --model llama3.2:3b
```

### Mode interactif sans réponse baseline (plus rapide)

```bash
python lab_rag_sparql_gen.py --model llama3.2:3b --no-baseline
```

---

## Commandes disponibles (mode interactif)

| Commande | Description |
|---|---|
| `<question>` | Poser une question au Knowledge Graph |
| `explore <nom>` | Inspecter tous les triplets d'une entité |
| `path <A> to <B>` | Trouver le chemin entre deux entités |
| `export` | Exporter le dernier résultat en JSON |
| `eval` | Lancer l'évaluation complète (7 questions) |
| `schema` | Afficher le résumé du schéma |
| `stats` | Statistiques du graphe |
| `cache clear` | Vider le cache de requêtes |
| `help` | Afficher l'aide |
| `quit` / `exit` | Quitter |

---

## Flags disponibles

| Flag | Description |
|---|---|
| `--model <nom>` | Modèle Ollama à utiliser (défaut : `llama3.2:3b`) |
| `--ttl <fichier>` | Chemin vers le fichier TTL (défaut : `expanded_kb_step4.ttl`) |
| `--eval` | Lancer l'évaluation et quitter |
| `--no-baseline` | Ne pas afficher la réponse sans KG |
| `--no-synthesis` | Ne pas synthétiser les résultats en langage naturel |
| `--no-cache` | Désactiver le cache de requêtes |

---

## Exemples de questions

```
Which entities are mentioned in pages about Iron Man?
List all Marvel characters (Person entities) with their labels.
What organizations exist in the knowledge graph?
How many entities of each type are in the graph?
Which private entities have a Wikidata equivalent (owl:sameAs)?
List all locations (Place or GPE) with their labels.
```

---

## Pipeline

```
Question (NL)
  → Détection d'intent (aggregate / provenance / type_filter / relation / general)
  → Schéma question-aware (prédicats + entités correspondantes)
  → Prompt few-shot → LLM (Ollama)
  → Extraction + post-traitement SPARQL
  → Exécution rdflib (auto-réparation jusqu'à 3 tentatives)
  → Synthèse LLM → Réponse en langage naturel
```

---

## Résultats d'évaluation (llama3.2:3b)

| Question | Statut | Temps |
|---|---|---|
| Q1 — List all Marvel characters (Person) | ✅ OK | ~8.7s |
| Q2 — Entities mentioned in Iron Man pages | ✅ OK | ~4.3s (cache) |
| Q3 — Organizations in the graph | ✅ OK | ~7s |
| Q4 — Count entities by type | ✅ OK | ~6s |
| Q5 — Entities on more than one page | ❌ 0 rows (structure KG) | ~5.7s |
| Q6 — Entities with Wikidata equivalent | ✅ OK — 319 résultats | ~9.2s |
| Q7 — All locations (Place/GPE) | ✅ OK | ~7s |

**Score : 6/7** — L'échec de Q5 est dû au stockage des pages en littéraux
dans le KG (non en URIs distincts), pas à une erreur de génération SPARQL.

