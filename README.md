# web-mining-kb-project
# 🕸️ Marvel Knowledge Graph — Web Mining & Semantics

> **Master 1 Intelligence Artificielle & Data Science**  
> Auteurs : Ali DABALE ALI · Thom CHHUN · Mars 2026

Pipeline complet : **Web Scraping → Knowledge Graph → Embedding → RAG chatbot**  
sur l'univers Marvel, entièrement local (aucune API externe payante).

---

## 📊 Résultats clés

| Étape | Résultat |
|---|---|
| Pages crawlées | 15 pages Marvel.com |
| Entités extraites | 434 uniques (NER spaCy Transformer) |
| Knowledge Graph | **9 811 triplets**, 4 342 entités |
| Alignement Wikidata | **84%** des entités liées (owl:sameAs) |
| KGE — TransE MRR | **0.090** (meilleur modèle) |
| RAG évaluation | **6/7 questions correctes** |

---

## 🗂️ Structure du projet

```
projet-webscrap/
├─ src/
│   ├─ crawl/              # Crawler httpx + trafilatura
│   │   └─ Td1_webscrapping.ipynb
│   ├─ kg/                 # Construction KB + alignement Wikidata + expansion
│   │   └─ Projectweb_TD4.ipynb
│   ├─ kge/                # Knowledge Graph Embedding (PyKEEN)
│   │   └─ td5.ipynb
│   └─ rag/                # Pipeline SPARQL-RAG + LLM local
│       └─ lab_rag_sparql_gen.py
├─ data/
│   ├─ samples/
│   │   ├─ crawler_output.jsonl        # Extrait du crawl (15 pages)
│   │   ├─ extracted_knowledge.csv     # Entités NER extraites
│   │   ├─ entity_linking_mapping.csv  # Table alignement entités
│   │   ├─ predicate_alignment_mapping.csv
│   │   └─ kb_statistics.csv
│   └─ README.md           # Instructions téléchargement données complètes
├─ kg_artifacts/
│   ├─ private_kb_step1.ttl            # KB initiale (1 332 triplets)
│   ├─ expanded_kb_step4.ttl           # KB étendue (9 811 triplets)
│   └─ family.owl                      # Ontologie SWRL (OWLReady2)
├─ kge_datasets/
│   ├─ train.txt                       # 80% — 4 725 triplets
│   ├─ valid.txt                       # 10% — 226 triplets
│   └─ test.txt                        # 10% — 259 triplets
├─ reports/
│   ├─ rapport_final.pdf
│   ├─ projet_webscrap_td4.pdf
│   ├─ projet_webscrap_td5.pdf
│   └─ projet_webscrap_td6.pdf
├─ README.md
├─ requirements.txt
├─ .gitignore
└─ LICENSE
```

---

## ⚙️ Installation

### Prérequis

- Python ≥ 3.9
- [Ollama](https://ollama.com/) installé (pour le module RAG uniquement)
- RAM : **8 Go minimum** (16 Go recommandé pour PyKEEN + spaCy Transformer)
- CPU : toutes les étapes tournent sur CPU (GPU optionnel pour KGE)

### 1. Cloner le repo

```bash
git clone https://github.com/<votre-username>/projet-webscrap.git
cd projet-webscrap
```

### 2. Créer l'environnement virtuel

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

---

## 🚀 Lancer chaque module

### Module 1 — Web Scraping & NER (TD1)

```bash
jupyter notebook src/crawl/Td1_webscrapping.ipynb
```
**Produit :** `data/samples/crawler_output.jsonl`, `data/samples/extracted_knowledge.csv`

### Module 2 — KB Construction & Expansion (TD4)

```bash
jupyter notebook src/kg/Projectweb_TD4.ipynb
```
**Produit :** `kg_artifacts/expanded_kb_step4.ttl`, `data/samples/entity_linking_mapping.csv`

### Module 3 — Knowledge Graph Embedding (TD5)

```bash
jupyter notebook src/kge/td5.ipynb
```
**Produit :** `kge_datasets/train.txt`, `valid.txt`, `test.txt` + métriques MRR/Hits

### Module 4 — SPARQL-RAG (TD6)

Voir section dédiée ci-dessous.

---

## 🤖 Lancer le RAG (demo)

### 1. Démarrer Ollama

```bash
ollama serve
```

### 2. Télécharger le modèle

```bash
ollama pull llama3.2:3b      # recommandé — rapide et léger
# ou
ollama pull llama3.1:8b      # meilleure qualité SPARQL
```

### 3. Vérifier qu'Ollama fonctionne

```bash
curl http://localhost:11434
# → Ollama is running
```

### 4. Lancer l'évaluation complète (7 questions)

```bash
cd src/rag
python lab_rag_sparql_gen.py \
  --ttl ../../kg_artifacts/expanded_kb_step4.ttl \
  --model llama3.2:3b \
  --eval
```

### 5. Mode interactif

```bash
python lab_rag_sparql_gen.py \
  --ttl ../../kg_artifacts/expanded_kb_step4.ttl \
  --model llama3.2:3b

# Sans réponse baseline (plus rapide)
python lab_rag_sparql_gen.py \
  --ttl ../../kg_artifacts/expanded_kb_step4.ttl \
  --model llama3.2:3b \
  --no-baseline
```

### Commandes interactives disponibles

| Commande | Description |
|---|---|
| `<question>` | Interroger le KG en langage naturel |
| `explore <nom>` | Inspecter tous les triplets d'une entité |
| `path <A> to <B>` | Chemin relationnel entre deux entités |
| `export` | Exporter le résultat en JSON |
| `eval` | Lancer l'évaluation 7 questions |
| `stats` | Statistiques du graphe |
| `schema` | Afficher le schéma du graphe |
| `cache clear` | Vider le cache de requêtes |

### Flags disponibles

| Flag | Description |
|---|---|
| `--model` | Modèle Ollama (défaut : `llama3.2:3b`) |
| `--ttl` | Chemin vers le fichier TTL |
| `--eval` | Évaluation et quitter |
| `--no-baseline` | Pas de réponse sans KG |
| `--no-synthesis` | Pas de synthèse LLM |
| `--no-cache` | Désactiver le cache |

---

## 📸 Screenshot — Demo RAG

```
╔══════════════════════════════════════════════╗
║   Marvel Knowledge Graph  —  SPARQL-RAG     ║
╚══════════════════════════════════════════════╝
  Loading expanded_kb_step4.ttl … 9,811 triples (0.3s)
  Building indexes … done (0.0s)

❓ > Which entities are mentioned in pages about Iron Man?

  Status  : OK ✓  (4.3s)

  Results : 50 row(s)
  entity            label
  ent:afghani...    Afghanistan
  ent:aldrich-k...  Aldrich Killian
  ent:avengers      Avengers
  ent:black-wid...  Black Widow
  ent:howard-st...  Howard Stark
  … and 25 more rows (type 'export' to see all)

  📋 All labels found:
  Afghanistan, Aldrich Killian, Avengers, Black Widow, Bruce Banner,
  Captain America, Doctor Strange, HYDRA, Howard Stark … (+30 more)

  💬 Answer:
  There are 50 entities mentioned in pages about Iron Man.
  The most notable include Howard Stark, Whiplash (Ivan Vanko),
  and Justin Hammer. Aldrich Killian is also relevant as his rival.
```

---

## 📋 Configuration matérielle

| Composant | Minimum | Utilisé dans ce projet |
|---|---|---|
| RAM | 8 Go | 16 Go |
| CPU | 4 cœurs | Intel Core i7 (8 cœurs) |
| GPU | Non requis | Non utilisé (CPU only) |
| OS | Windows / Linux / macOS | Windows 11 |
| Python | 3.9 | 3.12 |
| Espace disque | 5 Go | ~3 Go |

---

## 📈 Résultats d'évaluation RAG

| Question | Statut | Temps |
|---|---|---|
| Q1 — List all Marvel characters (Person) | ✅ OK | ~8.7s |
| Q2 — Entities in Iron Man pages | ✅ OK | ~4.3s |
| Q3 — Organizations in the graph | ✅ OK | ~7s |
| Q4 — Count entities by type | ✅ OK | ~6s |
| Q5 — Entities on more than one page | ❌ 0 rows* | ~5.7s |
| Q6 — Entities with Wikidata (owl:sameAs) | ✅ OK — 319 résultats | ~9.2s |
| Q7 — All locations (Place/GPE) | ✅ OK | ~7s |

*Q5 : pages stockées en littéraux dans le KG (non en URIs distinctes) — problème structurel, pas une erreur de génération SPARQL.

---

## 📄 Licence

MIT License — voir `LICENSE`
