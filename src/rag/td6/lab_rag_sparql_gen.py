"""
╔══════════════════════════════════════════════════════════════╗
║          lab_rag_sparql_gen.py  —  Marvel KG RAG             ║
║  SPARQL-generation RAG over an RDF Knowledge Graph           ║
║  with local LLM (Ollama) + rdflib                            ║
╠══════════════════════════════════════════════════════════════╣
║  Pipeline:                                                   ║
║    NL Question                                               ║
║    → intent detection (count / search / list / relate)       ║
║    → dynamic schema retrieval (question-aware context)       ║
║    → few-shot prompt with Marvel examples                    ║
║    → LLM generates SPARQL                                    ║
║    → auto prefix injection + syntax post-processing          ║
║    → rdflib execution                                        ║
║    → up to 3 self-repair attempts with targeted feedback     ║
║    → LLM synthesises rows into a natural language answer     ║
║    → grounded, factual response                              ║
╠══════════════════════════════════════════════════════════════╣
║  Features:                                                   ║
║    • Intent-aware schema: injects only relevant predicates   ║
║    • Full entity index built at startup for fast lookup      ║
║    • Relation explorer: find paths between two entities      ║
║    • Aggregate queries (COUNT, GROUP BY) handled natively    ║
║    • Query history with ↑ navigation (readline)              ║
║    • Pretty table renderer with full-width columns           ║
║    • JSON export of any result set                           ║
║    • Query caching (MD5) across sessions                     ║
║    • --model flag: swap LLM without code changes             ║
╚══════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import re
import sys
import time
import json
import hashlib
import argparse
import textwrap
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Tuple

import requests
from rdflib import Graph, URIRef, Literal
from rdflib.namespace import RDF, RDFS, OWL

# ─────────────────────────────────────────────────────────────
# Optional readline (history + arrow keys)
# ─────────────────────────────────────────────────────────────
try:
    import readline
    readline.set_history_length(200)
    _HAS_READLINE = True
except ImportError:
    _HAS_READLINE = False  # Windows without pyreadline

# ══════════════════════════════════════════════════════════════
# ❶  CONFIGURATION
# ══════════════════════════════════════════════════════════════
TTL_FILE       = "expanded_kb_step4.ttl"
OLLAMA_URL     = "http://localhost:11434/api/generate"
OLLAMA_MODEL   = "llama3.2:3b"   # ← change with --model flag

MAX_PRED_SCHEMA  = 30   # predicates shown in full schema
MAX_PRED_FOCUSED = 15   # predicates shown in focused schema
MAX_CLASSES      = 15
ENTITY_EXAMPLES  = 30
MAX_REPAIR_TRIES = 3
CACHE_FILE       = ".sparql_cache.json"
DISPLAY_ROWS     = 25   # max rows shown in terminal
COL_WIDTH        = 40   # max chars per table column

PRIVATE_NS = "http://example.org/mykb/"
ENT_NS     = "http://example.org/mykb/entity/"
PAGE_NS    = "http://example.org/mykb/page/"
WD_NS      = "http://www.wikidata.org/entity/"
WDT_NS     = "http://www.wikidata.org/prop/direct/"
RDFS_LABEL = str(RDFS.label)
RDF_TYPE   = str(RDF.type)
OWL_SAME   = str(OWL.sameAs)

# ══════════════════════════════════════════════════════════════
# ❷  TERMINAL COLOURS
# ══════════════════════════════════════════════════════════════
class C:
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    CYAN    = "\033[96m"
    BLUE    = "\033[94m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    MAGENTA = "\033[95m"
    RED     = "\033[91m"
    GREY    = "\033[90m"
    RESET   = "\033[0m"

def cc(color: str, text: str) -> str:
    return f"{color}{text}{C.RESET}"

def _sep(title: str = "", width: int = 64, char: str = "─") -> None:
    line = char * width
    if title:
        print(f"\n{cc(C.CYAN, line)}")
        print(cc(C.BOLD, f"  {title}"))
        print(cc(C.CYAN, line))
    else:
        print(cc(C.DIM, line))

# ══════════════════════════════════════════════════════════════
# ❸  LLM CLIENT
# ══════════════════════════════════════════════════════════════
def ask_llm(
    prompt: str,
    model: str = OLLAMA_MODEL,
    temperature: float = 0.05,
    max_tokens: int = 600,
    timeout: int = 240,
) -> str:
    """POST to Ollama REST API, return response text."""
    payload = {
        "model":   model,
        "prompt":  prompt,
        "stream":  False,
        "options": {
            "temperature":  temperature,
            "num_predict":  max_tokens,
            "top_p":        0.9,
            "repeat_penalty": 1.1,
        },
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            cc(C.RED, "Cannot reach Ollama at http://localhost:11434\n")
            + "  → Start it with:  ollama serve"
        )
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Ollama HTTP {e}")

# ══════════════════════════════════════════════════════════════
# ❹  GRAPH LOADING + IN-MEMORY INDEX
# ══════════════════════════════════════════════════════════════
class MarvelGraph:
    """
    Wraps rdflib.Graph with precomputed indexes for fast retrieval.
    Built once at startup; used by all pipeline steps.
    """

    def __init__(self, ttl_path: str) -> None:
        path = Path(ttl_path)
        if not path.exists():
            raise FileNotFoundError(f"TTL file not found: {ttl_path}")

        print(cc(C.BOLD, f"  Loading {ttl_path} …"), end=" ", flush=True)
        t0 = time.time()
        self.g = Graph()
        self.g.parse(str(path), format="turtle")
        elapsed = round(time.time() - t0, 1)
        print(cc(C.GREEN, f"{len(self.g):,} triples ({elapsed}s)"))

        print(cc(C.BOLD, "  Building indexes …"), end=" ", flush=True)
        t0 = time.time()
        self._build_indexes()
        elapsed = round(time.time() - t0, 1)
        print(cc(C.GREEN, f"done ({elapsed}s)"))

    # ── Index construction ────────────────────────────────────
    def _build_indexes(self) -> None:
        self.label_to_uris: Dict[str, List[str]] = defaultdict(list)
        self.uri_to_labels: Dict[str, List[str]] = defaultdict(list)
        self.uri_to_types:  Dict[str, List[str]] = defaultdict(list)
        self.pred_counter:  Counter               = Counter()
        self.type_counter:  Counter               = Counter()

        for s, p, o in self.g:
            ps, ss, os = str(p), str(s), str(o)
            self.pred_counter[ps] += 1

            if ps == RDFS_LABEL and isinstance(o, Literal):
                lbl = str(o)
                self.label_to_uris[lbl.lower()].append(ss)
                self.uri_to_labels[ss].append(lbl)

            if ps == RDF_TYPE:
                self.uri_to_types[ss].append(os)
                self.type_counter[os] += 1

        # Sorted predicate list (most used first)
        self.top_predicates: List[str] = [
            p for p, _ in self.pred_counter.most_common(MAX_PRED_SCHEMA)
        ]

        # Distinct classes
        self.classes: List[str] = list(
            {c for c in self.type_counter if self.type_counter[c] >= 1}
        )[:MAX_CLASSES]

        # Private entity sample with labels
        self.entity_sample: List[Tuple[str, str, str]] = []  # (label, type, uri)
        for uri, labels in list(self.uri_to_labels.items())[:ENTITY_EXAMPLES]:
            if not uri.startswith(ENT_NS):
                continue
            lbl  = labels[0] if labels else uri.split("/")[-1]
            types = self.uri_to_types.get(uri, ["?"])
            typ   = types[0].split("/")[-1].split("#")[-1]
            self.entity_sample.append((lbl, typ, uri))
        self.entity_sample.sort(key=lambda x: x[0].lower())

    # ── Lookup helpers ────────────────────────────────────────
    def find_by_label(self, name: str) -> List[str]:
        """Return URIs whose label contains `name` (case-insensitive)."""
        needle = name.lower()
        return [
            uri
            for key, uris in self.label_to_uris.items()
            if needle in key
            for uri in uris
        ]

    def neighbors(self, uri: str, limit: int = 20) -> List[Tuple[str, str]]:
        """Return (predicate, object) pairs for a given subject URI."""
        out = []
        for _, p, o in self.g.triples((URIRef(uri), None, None)):
            out.append((str(p), str(o)))
            if len(out) >= limit:
                break
        return out

    def find_path(self, uri_a: str, uri_b: str, max_hops: int = 2) -> List[List]:
        """BFS to find shortest relation path between two entity URIs."""
        from collections import deque
        visited = {uri_a}
        queue: deque = deque([[(uri_a, "", "")]])
        while queue:
            path = queue.popleft()
            if len(path) > max_hops + 1:
                return []
            current = path[-1][0]
            for p, o in self.neighbors(current, limit=50):
                o_str = str(o)
                if o_str == uri_b:
                    return path + [(o_str, "", "")]
                if o_str not in visited:
                    visited.add(o_str)
                    queue.append(path + [(o_str, p, current)])
        return []

    # ── Stats ─────────────────────────────────────────────────
    def stats(self) -> str:
        n_priv = sum(1 for u in self.uri_to_labels if u.startswith(ENT_NS))
        n_wd   = sum(1 for u in self.uri_to_labels if u.startswith(WD_NS))
        n_rels = len(self.pred_counter)
        return (
            f"{len(self.g):,} triples | "
            f"{n_priv} private entities | "
            f"{n_wd} Wikidata entities | "
            f"{n_rels} distinct predicates"
        )

    def run_sparql(self, query: str) -> Tuple[List[str], List[Tuple]]:
        res   = self.g.query(query)
        vars_ = [str(v) for v in res.vars]
        rows  = [tuple(str(c) for c in r) for r in res]
        return vars_, rows

# ══════════════════════════════════════════════════════════════
# ❺  SCHEMA SUMMARY  (question-aware "retrieval")
# ══════════════════════════════════════════════════════════════
_PREFIX_BLOCK = """\
PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl:  <http://www.w3.org/2002/07/owl#>
PREFIX xsd:  <http://www.w3.org/2001/XMLSchema#>
PREFIX mykb: <http://example.org/mykb/>
PREFIX ent:  <http://example.org/mykb/entity/>
PREFIX page: <http://example.org/mykb/page/>
PREFIX wd:   <http://www.wikidata.org/entity/>
PREFIX wdt:  <http://www.wikidata.org/prop/direct/>"""

def _detect_intent(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("how many", "count", "number of", "total")):
        return "aggregate"
    if any(w in q for w in ("linked to", "related to", "connected", "same as", "wikidata", "equivalent")):
        return "relation"
    if any(w in q for w in ("page", "mentioned", "mention", "source", "url", "website", "appear")):
        return "provenance"
    if any(w in q for w in ("type", "class", "category", "kind", "organization", "person", "place", "location", "gpe")):
        return "type_filter"
    return "general"

def build_schema(mg: MarvelGraph, question: str = "") -> str:
    intent = _detect_intent(question)

    # Focused predicate list: top global + intent-specific boost
    intent_keywords = {
        "aggregate":   ["type", "label"],
        "relation":    ["sameAs", "mentionedIn", "label"],
        "provenance":  ["mentionedIn", "sourceURL", "label"],
        "type_filter": ["type", "label"],
        "general":     [],
    }
    priority = intent_keywords.get(intent, [])

    preds = sorted(
        mg.top_predicates[:MAX_PRED_FOCUSED],
        key=lambda p: (0 if any(k in p for k in priority) else 1, p)
    )

    pred_block = "\n".join(f"  {p}" for p in preds)
    cls_block  = "\n".join(f"  {c}" for c in mg.classes)
    ent_block  = "\n".join(
        f'  "{lbl}" ({typ})  ->  <{uri}>'
        for lbl, typ, uri in mg.entity_sample[:20]
    )

    # Include entities that match question keywords for grounding
    question_words = [w for w in re.split(r"\W+", question) if len(w) > 3]
    matched = []
    for word in question_words[:4]:
        hits = mg.find_by_label(word)[:3]
        for uri in hits:
            lbl = mg.uri_to_labels.get(uri, [uri.split("/")[-1]])[0]
            matched.append(f'  "{lbl}"  ->  <{uri}>')
    grounding = "\n".join(matched) if matched else "  (none matched)"

    return f"""{_PREFIX_BLOCK}

# Graph: {mg.stats()}
# Query intent detected: {intent}

# Most-used predicates (top {MAX_PRED_FOCUSED})
{pred_block}

# Entity types / classes
{cls_block}

# Entity examples  (label | type | URI)
{ent_block}

# Entities matching your question keywords
{grounding}
""".strip()

# ══════════════════════════════════════════════════════════════
# ❻  FEW-SHOT SPARQL EXAMPLES
# ══════════════════════════════════════════════════════════════
FEW_SHOT = """
=== FEW-SHOT SPARQL EXAMPLES ===

Q: List all Marvel characters (Person) with their labels.
```sparql
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX mykb: <http://example.org/mykb/>
SELECT DISTINCT ?entity ?label WHERE {
  ?entity a mykb:Person ; rdfs:label ?label .
} ORDER BY ?label LIMIT 50
```

Q: Which entities are mentioned in Iron Man pages?
```sparql
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX mykb: <http://example.org/mykb/>
SELECT DISTINCT ?entity ?label WHERE {
  ?entity mykb:mentionedIn ?page ; rdfs:label ?label .
  FILTER(CONTAINS(LCASE(STR(?page)), "iron-man"))
} ORDER BY ?label LIMIT 50
```

Q: What organizations exist in the graph?
```sparql
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX mykb: <http://example.org/mykb/>
SELECT DISTINCT ?org ?label WHERE {
  ?org a mykb:Organization ; rdfs:label ?label .
} ORDER BY ?label
```

Q: How many entities of each type are there?
```sparql
PREFIX mykb: <http://example.org/mykb/>
SELECT ?type (COUNT(DISTINCT ?e) AS ?count) WHERE {
  ?e a ?type .
  FILTER(STRSTARTS(STR(?type), "http://example.org/mykb/"))
} GROUP BY ?type ORDER BY DESC(?count)
```

Q: Which entities are linked to Thor via owl:sameAs?
```sparql
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl:  <http://www.w3.org/2002/07/owl#>
SELECT ?priv ?wd ?label WHERE {
  ?priv rdfs:label ?label .
  FILTER(CONTAINS(LCASE(STR(?label)), "thor"))
  ?priv owl:sameAs ?wd .
}
```

Q: Which entities appear on multiple Marvel pages?
```sparql
PREFIX mykb: <http://example.org/mykb/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?entity ?label (COUNT(DISTINCT ?page) AS ?pages) WHERE {
  ?entity mykb:mentionedIn ?page ; rdfs:label ?label .
} GROUP BY ?entity ?label HAVING(?pages > 1) ORDER BY DESC(?pages) LIMIT 20
```

Q: List all GPE/Place locations with labels.
```sparql
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX mykb: <http://example.org/mykb/>
SELECT DISTINCT ?loc ?label WHERE {
  { ?loc a mykb:Place } UNION { ?loc a mykb:GPE }
  ?loc rdfs:label ?label .
} ORDER BY ?label
```
"""

# ══════════════════════════════════════════════════════════════
# ❼  SPARQL GENERATION PROMPT
# ══════════════════════════════════════════════════════════════
SYSTEM = """\
You are an expert SPARQL 1.1 query generator for a Marvel Knowledge Graph.

GRAPH STRUCTURE:
- Private entities live at: <http://example.org/mykb/entity/NAME>
- Wikidata entities live at: <http://www.wikidata.org/entity/QXXX>
- Pages live at:             <http://example.org/mykb/page/URL>
- Use mykb:mentionedIn to link entities to pages.
- Use rdfs:label for human-readable names.
- Use owl:sameAs to link private ↔ Wikidata entities.

GOLDEN RULES:
1. Use ONLY these prefixes: rdf, rdfs, owl, xsd, mykb, ent, page, wd, wdt.
   NEVER use: foaf, schema, dc, dcterms, skos, brick, csvw, prov, sh, or any other prefix.
2. Use ONLY predicates shown in the SCHEMA — never invent new ones.
3. Name search → FILTER(CONTAINS(LCASE(?label), LCASE("term")))
4. Always add LIMIT (default 50) unless using GROUP BY / COUNT.
5. Use ORDER BY ?label for readability.
6. Return ONLY the SPARQL inside one ```sparql fence — NOTHING ELSE outside it.\
"""

def make_prompt(schema: str, question: str) -> str:
    return f"""{SYSTEM}

{FEW_SHOT}

=== SCHEMA SUMMARY ===
{schema}

=== QUESTION ===
{question}

```sparql"""

# ══════════════════════════════════════════════════════════════
# ❽  SPARQL EXTRACTION + POST-PROCESSING
# ══════════════════════════════════════════════════════════════
_FENCE_RE = re.compile(r"```(?:sparql)?\s*(.*?)(?:```|$)", re.IGNORECASE | re.DOTALL)

_AUTO_PREFIX = {
    "rdfs:":  "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>",
    "rdf:":   "PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>",
    "owl:":   "PREFIX owl:  <http://www.w3.org/2002/07/owl#>",
    "xsd:":   "PREFIX xsd:  <http://www.w3.org/2001/XMLSchema#>",
    "mykb:":  "PREFIX mykb: <http://example.org/mykb/>",
    "ent:":   "PREFIX ent:  <http://example.org/mykb/entity/>",
    "page:":  "PREFIX page: <http://example.org/mykb/page/>",
    "wd:":    "PREFIX wd:   <http://www.wikidata.org/entity/>",
    "wdt:":   "PREFIX wdt:  <http://www.wikidata.org/prop/direct/>",
}

# Only these prefix short-names are allowed — everything else is stripped
_ALLOWED_PREFIXES = {
    "rdf", "rdfs", "owl", "xsd",
    "mykb", "ent", "page", "wd", "wdt",
    "ns1", "ns2", "ns3",
}

def _strip_unknown_prefixes(query: str) -> str:
    """
    Remove PREFIX declarations not in _ALLOWED_PREFIXES.
    Kills the flood of brick:/csvw:/foaf:/schema: etc. that large models hallucinate.
    """
    lines = query.splitlines()
    cleaned = []
    for line in lines:
        m = re.match(r"^\s*PREFIX\s+(\w+)\s*:", line, re.IGNORECASE)
        if m:
            if m.group(1).lower() in _ALLOWED_PREFIXES:
                cleaned.append(line)
            # silently drop unknown prefixes
        else:
            cleaned.append(line)
    return "\n".join(cleaned)

def _inject_prefixes(query: str) -> str:
    declared = set(re.findall(r"PREFIX\s+(\w+):", query, re.IGNORECASE))
    adds = [
        decl for pfx, decl in _AUTO_PREFIX.items()
        if pfx.rstrip(":") not in declared and pfx in query
    ]
    return ("\n".join(adds) + "\n" + query).strip() if adds else query

def _clean(query: str) -> str:
    query = re.sub(r"^```\w*\s*", "", query, flags=re.MULTILINE)
    query = re.sub(r"```\s*$",    "", query, flags=re.MULTILINE)
    query = re.sub(r"\n{3,}", "\n\n", query)
    return query.strip()

def extract_sparql(raw: str) -> str:
    m = _FENCE_RE.search(raw)
    query = m.group(1).strip() if m else raw

    # fallback: find SELECT line
    if not re.search(r"^\s*SELECT", query, re.IGNORECASE | re.MULTILINE):
        lines = raw.splitlines()
        start = next(
            (i for i, l in enumerate(lines) if l.strip().upper().startswith("SELECT")),
            None,
        )
        query = "\n".join(lines[start:]) if start is not None else raw

    query = _clean(query)
    query = _strip_unknown_prefixes(query)  # ← strip hallucinated prefixes
    query = _inject_prefixes(query)
    return query

# ══════════════════════════════════════════════════════════════
# ❾  CACHE
# ══════════════════════════════════════════════════════════════
def load_cache() -> Dict[str, str]:
    try:
        return json.loads(Path(CACHE_FILE).read_text(encoding="utf-8"))
    except Exception:
        return {}

def save_cache(cache: Dict[str, str]) -> None:
    try:
        Path(CACHE_FILE).write_text(
            json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass

def cache_key(question: str, model: str) -> str:
    return hashlib.md5(f"{model}::{question.lower().strip()}".encode()).hexdigest()

# ══════════════════════════════════════════════════════════════
# ❿  SELF-REPAIR LOOP
# ══════════════════════════════════════════════════════════════
_REPAIR_SYS = """\
The SPARQL query below failed to execute. Using the ERROR and SCHEMA, produce
a corrected SPARQL 1.1 query. Keep it simple. Return ONLY the corrected SPARQL
inside one ```sparql fence.\
"""

def _repair_prompt(schema: str, question: str, bad: str, error: str) -> str:
    return f"""{_REPAIR_SYS}

SCHEMA:
{schema}

QUESTION: {question}

FAILED QUERY:
{bad}

ERROR: {error}

```sparql"""

def generate_sparql(
    mg: MarvelGraph,
    question: str,
    model: str,
    cache: Optional[Dict],
) -> Tuple[str, bool, Optional[str]]:
    """
    Generate SPARQL, execute, repair up to MAX_REPAIR_TRIES times.
    Returns (final_query, was_repaired, error_or_None).
    """
    key = cache_key(question, model)
    schema = build_schema(mg, question)   # question-aware retrieval

    if cache is not None and key in cache:
        query = cache[key]
        print(cc(C.DIM, "  [cache hit]"))
    else:
        raw   = ask_llm(make_prompt(schema, question), model=model)
        query = extract_sparql(raw)
        if cache is not None:
            cache[key] = query
            save_cache(cache)

    repaired   = False
    last_error = None

    for attempt in range(MAX_REPAIR_TRIES + 1):
        try:
            mg.run_sparql(query)          # syntax check
            return query, repaired, None
        except Exception as e:
            last_error = str(e)
            if attempt == MAX_REPAIR_TRIES:
                break
            print(cc(C.YELLOW, f"  ⚠ Attempt {attempt+1} failed — repairing…"))
            raw   = ask_llm(_repair_prompt(schema, question, query, last_error), model=model)
            query = extract_sparql(raw)
            repaired = True
            if cache is not None:
                cache[key] = query
                save_cache(cache)

    return query, repaired, last_error

# ══════════════════════════════════════════════════════════════
# ⓫  RESULT SYNTHESIS  (rows → natural language)
# ══════════════════════════════════════════════════════════════
def synthesise(
    question: str,
    vars_: List[str],
    rows: List[Tuple],
    model: str,
) -> str:
    if not rows:
        return "The knowledge graph contains no data matching this question."

    # Shorten URIs for readability before sending to LLM
    def _shorten(val: str) -> str:
        return (val
                .replace(ENT_NS,  "")
                .replace(PAGE_NS, "")
                .replace(WD_NS,   "wd:")
                .replace(PRIVATE_NS, ""))

    header   = " | ".join(vars_)
    body_rows = [" | ".join(_shorten(c) for c in r) for r in rows[:30]]
    body      = "\n".join(body_rows)
    n_total   = len(rows)
    extra     = f"\n[{n_total} total rows — showing first 30]" if n_total > 30 else f"\n[{n_total} rows total]"

    # Build a quick entity list for bullet-point style
    # Use the second column (label) if present, else first
    label_col = 1 if len(vars_) > 1 else 0
    labels = sorted({_shorten(r[label_col]) for r in rows if r[label_col]})[:40]
    label_list = ", ".join(labels)

    prompt = f"""\
You are a Marvel Knowledge Graph assistant. A SPARQL query was run against the knowledge graph
and returned the table below. Your task is to write a clear, factual answer to the question
using ONLY the data in the table — do NOT invent or add any information not present.

QUESTION: {question}

QUERY RESULTS ({n_total} rows):
{header}
{body}{extra}

ENTITY LABELS FOUND: {label_list}

Instructions:
- Start directly with the answer (no preamble like "Based on the table...").
- Mention the total count of results.
- List the most notable entities by their label names.
- Keep the answer to 3–5 sentences maximum.

Answer:"""

    return ask_llm(prompt, model=model, temperature=0.15, max_tokens=400)

# ══════════════════════════════════════════════════════════════
# ⓬  BASELINE
# ══════════════════════════════════════════════════════════════
def answer_no_rag(question: str, model: str) -> str:
    prompt = (
        "You are a Marvel universe expert. Answer the question below accurately and concisely "
        "using only your training knowledge — no external tools or made-up facts.\n"
        "Keep your answer under 5 sentences.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    return ask_llm(prompt, model=model, temperature=0.3, max_tokens=250)

# ══════════════════════════════════════════════════════════════
# ⓭  FULL RAG PIPELINE
# ══════════════════════════════════════════════════════════════
def rag_pipeline(
    mg: MarvelGraph,
    question: str,
    model: str,
    cache: Optional[Dict],
    do_synthesis: bool = True,
) -> dict:
    t0 = time.time()
    query, repaired, error = generate_sparql(mg, question, model, cache)

    vars_: List[str] = []
    rows:  List[Tuple] = []
    synthesis = ""

    if error is None:
        try:
            vars_, rows = mg.run_sparql(query)
        except Exception as e:
            error = str(e)

    if error is None and do_synthesis and rows:
        synthesis = synthesise(question, vars_, rows, model)

    return {
        "question":  question,
        "query":     query,
        "vars":      vars_,
        "rows":      rows,
        "synthesis": synthesis,
        "repaired":  repaired,
        "error":     error,
        "elapsed_s": round(time.time() - t0, 1),
    }

# ══════════════════════════════════════════════════════════════
# ⓮  DISPLAY HELPERS
# ══════════════════════════════════════════════════════════════
def _cell(text: str, width: int) -> str:
    text = text.replace(ENT_NS, "ent:").replace(WD_NS, "wd:").replace(PAGE_NS, "page:")
    if len(text) > width:
        text = text[:width - 1] + "…"
    return text.ljust(width)

def pretty_print(result: dict, show_query: bool = True) -> None:
    status = (
        cc(C.RED,    "ERROR ✗")    if result["error"]    else
        cc(C.YELLOW, "REPAIRED ⚡") if result["repaired"] else
        cc(C.GREEN,  "OK ✓")
    )
    print(f"\n  Status  : {status}  ({result['elapsed_s']}s)")

    if result["error"]:
        print(cc(C.RED, f"\n  Error : {result['error'][:300]}"))

    if show_query:
        print(cc(C.DIM, "\n  SPARQL:"))
        for line in result["query"].splitlines():
            print(cc(C.DIM, f"    {line}"))

    rows  = result.get("rows", [])
    vars_ = result.get("vars", [])

    if not rows:
        print(cc(C.YELLOW, "\n  ⚠  No rows returned."))
    else:
        col_w = [min(COL_WIDTH, max(len(v) + 2, 14)) for v in vars_]
        header = "  " + "  ".join(
            cc(C.BOLD, v.ljust(w)) for v, w in zip(vars_, col_w)
        )
        divider = "  " + "  ".join("─" * w for w in col_w)
        print(f"\n  Results : {cc(C.BOLD, str(len(rows)))} row(s)\n")
        print(header)
        print(cc(C.DIM, divider))
        for r in rows[:DISPLAY_ROWS]:
            print("  " + "  ".join(_cell(c, w) for c, w in zip(r, col_w)))
        if len(rows) > DISPLAY_ROWS:
            remaining = len(rows) - DISPLAY_ROWS
            print(cc(C.DIM, f"  … and {remaining} more rows (type 'export' to see all)"))

        # ── Quick entity label list ────────────────────────────
        label_col = 1 if len(vars_) > 1 else 0
        if vars_ and label_col < len(vars_):
            labels = sorted({_cell(r[label_col], 60).strip() for r in rows if len(r) > label_col})
            if labels:
                joined = ", ".join(labels[:20])
                if len(labels) > 20:
                    joined += f" … (+{len(labels)-20} more)"
                wrapped = textwrap.fill(joined, width=70, initial_indent="  ", subsequent_indent="  ")
                print(cc(C.CYAN, f"\n  📋 All labels found:\n{wrapped}"))

    if result.get("synthesis"):
        print()
        _sep("", width=64)
        wrapped = textwrap.fill(result["synthesis"], width=70, initial_indent="  ", subsequent_indent="  ")
        print(cc(C.GREEN + C.BOLD, f"  💬 Answer:"))
        print(cc(C.GREEN, wrapped))
        _sep("", width=64)

def export_json(result: dict, path: str = "result.json") -> None:
    data = {
        "question": result["question"],
        "sparql":   result["query"],
        "columns":  result["vars"],
        "rows":     [list(r) for r in result["rows"]],
        "answer":   result.get("synthesis", ""),
    }
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(cc(C.GREEN, f"  Exported → {path}"))

# ══════════════════════════════════════════════════════════════
# ⓯  SPECIAL COMMANDS
# ══════════════════════════════════════════════════════════════
def cmd_explore(mg: MarvelGraph, name: str) -> None:
    """Show all triples for an entity matching `name`."""
    uris = mg.find_by_label(name)
    if not uris:
        print(cc(C.YELLOW, f"  No entity found matching '{name}'"))
        return
    uri = uris[0]
    lbl = mg.uri_to_labels.get(uri, [uri])[0]
    _sep(f"Entity: {lbl}")
    print(f"  URI   : {uri}")
    print(f"  Types : {', '.join(mg.uri_to_types.get(uri, ['?']))}")
    print(cc(C.BOLD, "\n  Triples:"))
    for pred, obj in mg.neighbors(uri, limit=30):
        pred_s = pred.split("/")[-1].split("#")[-1]
        obj_s  = obj[:80]
        print(f"  {cc(C.CYAN, pred_s):<30} → {obj_s}")

def cmd_path(mg: MarvelGraph, a: str, b: str) -> None:
    """Find the shortest relation path between two entities."""
    uris_a = mg.find_by_label(a)
    uris_b = mg.find_by_label(b)
    if not uris_a or not uris_b:
        print(cc(C.YELLOW, "  One or both entities not found."))
        return
    path = mg.find_path(uris_a[0], uris_b[0])
    if not path:
        print(cc(C.YELLOW, f"  No path found between '{a}' and '{b}' within 2 hops."))
        return
    _sep(f"Path: {a}  →  {b}")
    for i, (uri, pred, _) in enumerate(path):
        lbl = mg.uri_to_labels.get(uri, [uri.split("/")[-1]])[0]
        if i == 0:
            print(f"  {cc(C.GREEN, lbl)}")
        else:
            pred_s = pred.split("/")[-1].split("#")[-1]
            print(f"    └─[{cc(C.CYAN, pred_s)}]→ {cc(C.GREEN, lbl)}")

# ══════════════════════════════════════════════════════════════
# ⓰  EVALUATION MODE
# ══════════════════════════════════════════════════════════════
EVAL_QUESTIONS = [
    ("Q1", "List all Marvel characters (Person entities) with their labels."),
    ("Q2", "Which entities are mentioned in pages about Iron Man?"),
    ("Q3", "What organizations exist in the knowledge graph?"),
    ("Q4", "How many entities of each type are in the graph?"),
    ("Q5", "Which entities appear on more than one Marvel page?"),
    ("Q6", "Which private entities have a Wikidata equivalent (owl:sameAs)?"),
    ("Q7", "List all locations (Place or GPE) with their labels."),
]

def run_evaluation(
    mg: MarvelGraph,
    model: str,
    cache: Dict,
    do_synthesis: bool,
) -> None:
    _sep("EVALUATION  —  Baseline vs SPARQL-RAG", char="═")
    scores = {"ok": 0, "repaired": 0, "error": 0}
    log = []

    for qid, question in EVAL_QUESTIONS:
        _sep(f"{qid}: {question}")

        print(cc(C.YELLOW, "\n[Baseline — LLM without KG]"))
        t0 = time.time()
        bl = answer_no_rag(question, model)
        bl_time = round(time.time() - t0, 1)
        print(f"  {bl[:500]}{'…' if len(bl) > 500 else ''}")
        print(cc(C.DIM, f"  ({bl_time}s)"))

        print(cc(C.CYAN, "\n[SPARQL-RAG — LLM + Knowledge Graph]"))
        res = rag_pipeline(mg, question, model, cache, do_synthesis)
        pretty_print(res)

        status = "error" if res["error"] else ("repaired" if res["repaired"] else "ok")
        scores[status] += 1
        log.append({
            "id":            qid,
            "question":      question,
            "baseline":      bl,
            "sparql":        res["query"],
            "rag_rows":      len(res["rows"]),
            "rag_answer":    res.get("synthesis", ""),
            "status":        status,
            "elapsed_s":     res["elapsed_s"],
        })

    _sep("EVALUATION SUMMARY", char="═")
    n = len(EVAL_QUESTIONS)
    print(f"  {cc(C.GREEN,  'Success (no repair)')} : {scores['ok']} / {n}")
    print(f"  {cc(C.YELLOW, 'Success (repaired) ')} : {scores['repaired']} / {n}")
    print(f"  {cc(C.RED,    'Failed             ')} : {scores['error']} / {n}")
    print(f"  Model used : {model}")

    out = Path("eval_results.json")
    out.write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(cc(C.GREEN, f"\n  Full log saved → {out}"))

# ══════════════════════════════════════════════════════════════
# ⓱  INTERACTIVE CLI
# ══════════════════════════════════════════════════════════════
HELP = """
┌─────────────────────────────────────────────────────────┐
│  COMMANDS                                               │
├─────────────────────────────────────────────────────────┤
│  <question>          Ask the Marvel Knowledge Graph     │
│  explore <n>      Inspect all triples for an entity  │
│  path <A> to <B>     Find relation path between two     │
│  export              Export last result to JSON         │
│  eval                Run full 7-question evaluation     │
│  schema              Print the schema summary           │
│  stats               Graph statistics                   │
│  cache clear         Clear the query cache              │
│  help                Show this message                  │
│  quit / exit         Exit                               │
├─────────────────────────────────────────────────────────┤
│  LAUNCH FLAGS                                           │
│  --no-baseline   Skip the no-KG baseline answer         │
│  --no-synthesis  Skip the LLM answer synthesis          │
│  --no-cache      Disable query caching                  │
└─────────────────────────────────────────────────────────┘
"""

def run_interactive(
    mg: MarvelGraph,
    model: str,
    cache: Dict,
    do_synthesis: bool,
    no_baseline: bool = False,
) -> None:
    _sep(f"Marvel KG — SPARQL-RAG  [{model}]", char="═")
    print(HELP)
    last_result: Optional[dict] = None

    while True:
        try:
            raw = input(cc(C.CYAN, "❓ > ")).strip()
        except (EOFError, KeyboardInterrupt):
            print(cc(C.DIM, "\nBye!"))
            break

        if not raw:
            continue
        cmd = raw.lower()

        # ── Special commands ──────────────────────────────
        if cmd in ("quit", "exit"):
            break

        elif cmd == "help":
            print(HELP)

        elif cmd == "stats":
            _sep("Graph Statistics")
            print(f"  {mg.stats()}")
            print(f"  {len(mg.label_to_uris)} distinct labels indexed")
            print(f"  Top-5 predicates:")
            for p, n in mg.pred_counter.most_common(5):
                pname = p.split("/")[-1].split("#")[-1]
                print(f"    {cc(C.CYAN, pname):<30} {n:,} triples")

        elif cmd == "schema":
            print(build_schema(mg))

        elif cmd == "cache clear":
            cache.clear()
            save_cache(cache)
            print(cc(C.GREEN, "  Cache cleared."))

        elif cmd == "export":
            if last_result:
                export_json(last_result)
            else:
                print(cc(C.YELLOW, "  No result to export yet."))

        elif cmd == "eval":
            run_evaluation(mg, model, cache, do_synthesis)

        elif cmd.startswith("explore "):
            name = raw[8:].strip()
            cmd_explore(mg, name)

        elif re.match(r"path\s+.+\s+to\s+.+", cmd, re.IGNORECASE):
            parts = re.split(r"\s+to\s+", raw[5:], maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                cmd_path(mg, parts[0].strip(), parts[1].strip())
            else:
                print(cc(C.YELLOW, "  Usage: path <EntityA> to <EntityB>"))

        # ── RAG question ──────────────────────────────────
        else:
            _sep(f"Q: {raw}")

            if not no_baseline:
                print(cc(C.YELLOW, "\n[Baseline — no KG]"))
                t0 = time.time()
                bl = answer_no_rag(raw, model)
                print(f"  {bl[:500]}{'…' if len(bl) > 500 else ''}")
                print(cc(C.DIM, f"  ({round(time.time()-t0,1)}s)"))

            print(cc(C.CYAN, "\n[SPARQL-RAG]"))
            last_result = rag_pipeline(mg, raw, model, cache, do_synthesis)
            pretty_print(last_result)

# ══════════════════════════════════════════════════════════════
# ⓲  ENTRY POINT
# ══════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SPARQL-generation RAG over the Marvel Knowledge Graph",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ttl",           default=TTL_FILE,      help="Path to TTL file")
    p.add_argument("--model",         default=OLLAMA_MODEL,  help="Ollama model name")
    p.add_argument("--eval",          action="store_true",   help="Run evaluation suite and exit")
    p.add_argument("--no-cache",      action="store_true",   help="Disable query caching")
    p.add_argument("--no-synthesis",  action="store_true",   help="Skip LLM synthesis step")
    p.add_argument("--no-baseline",   action="store_true",   help="Skip baseline (no-KG) answer")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    model  = args.model

    print(cc(C.BOLD + C.MAGENTA, """
╔══════════════════════════════════════════════╗
║   Marvel Knowledge Graph  —  SPARQL-RAG     ║
╚══════════════════════════════════════════════╝"""))

    mg     = MarvelGraph(args.ttl)
    cache  = {} if args.no_cache else load_cache()
    synth  = not args.no_synthesis
    no_bl  = args.no_baseline

    if args.eval:
        run_evaluation(mg, model, cache, synth)
    else:
        run_interactive(mg, model, cache, synth, no_bl)
