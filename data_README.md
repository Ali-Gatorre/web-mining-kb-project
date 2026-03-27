# 📦 Data — Marvel Knowledge Graph

Ce dossier contient les fichiers de données du projet.

## Fichiers inclus (`data/samples/`)

| Fichier | Description | Taille |
|---|---|---|
| `crawler_output.jsonl` | Sortie brute du crawler (15 pages) | ~500 Ko |
| `extracted_knowledge.csv` | Entités NER extraites (927 brutes, 434 nettoyées) | ~50 Ko |
| `entity_linking_mapping.csv` | Table d'alignement entités ↔ Wikidata (319 liées) | ~80 Ko |
| `predicate_alignment_mapping.csv` | Alignement prédicats privés ↔ Wikidata | ~5 Ko |
| `kb_statistics.csv` | Statistiques du KB (triplets, entités, relations) | ~2 Ko |

## Fichiers volumieux (non versionnés)

Le fichier `expanded_kb_step4.ttl` (9 811 triplets, ~4 Mo) est disponible dans `kg_artifacts/`.

Les fichiers de crawl complets (texte brut des 15 pages) sont disponibles sur demande.

## Reproduire les données

```bash
# Étape 1 — Recrawler les 15 pages seed
jupyter notebook ../src/crawl/Td1_webscrapping.ipynb

# Étape 2 — Reconstruire et étendre le KB
jupyter notebook ../src/kg/Projectweb_TD4.ipynb
```
