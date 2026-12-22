import io
import json
import math
import os
import urllib.request
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from mistralai import agents

DATAFRAMES: dict[str, pd.DataFrame] = {}

MAX_CSV_CHARS = 20_000_000
MAX_PREVIEW_ROWS = 20
MAX_AGG_ROWS = 50
MAX_UNIQUE_SUMMARY = 5

FilterOp = Literal[
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains",
    "not_contains",
    "in",
    "is_null",
    "not_null",
]

AggFn = Literal["count", "nunique", "sum", "mean", "median", "min", "max", "std"]


class Filter(BaseModel):
    column: str = Field(description="Column to filter on.")
    op: FilterOp = Field(description="Comparison operator.")
    value: float | str | list[float | str] | None = Field(
        default=None,
        description=(
            "Value to compare with. A number or string for most operators, "
            "a list for `in`, ignored for `is_null` and `not_null`."
        ),
    )


class Metric(BaseModel):
    column: str | None = Field(
        default=None,
        description="Column to aggregate. Required for every aggregation except `count`.",
    )
    agg: AggFn = Field(description="Aggregation to apply.")
    name: str | None = Field(
        default=None,
        description="Name of the result column. Defaults to `<agg>_<column>` or `count`.",
    )


def _clean(value: Any) -> Any:
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _records(df: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    return [
        {str(k): _clean(v) for k, v in row.items()}
        for row in df.head(limit).to_dict(orient="records")
    ]


def _get(name: str) -> pd.DataFrame:
    df = DATAFRAMES.get(name)
    if df is None:
        known = ", ".join(sorted(DATAFRAMES)) or "none"
        raise agents.ToolError(
            f"Unknown dataset '{name}'. Loaded datasets: {known}. "
            "Download the CSV again from Google Drive or OneDrive and call load_csv."
        )
    return df


def _column(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        raise agents.ToolError(
            f"Unknown column '{name}'. Available columns: {', '.join(map(str, df.columns))}."
        )
    return df[name]


def _apply_filters(df: pd.DataFrame, filters: list[Filter] | None) -> pd.DataFrame:
    for f in filters or []:
        s = _column(df, f.column)
        if f.op == "is_null":
            mask = s.isna()
        elif f.op == "not_null":
            mask = s.notna()
        elif f.op == "in":
            mask = s.isin(list(f.value or []))
        elif f.op == "contains":
            mask = s.astype(str).str.contains(str(f.value), case=False, na=False)
        elif f.op == "not_contains":
            mask = ~s.astype(str).str.contains(str(f.value), case=False, na=False)
        else:
            numeric = pd.to_numeric(s, errors="coerce")
            if numeric.notna().all():
                left, right = numeric, pd.to_numeric(pd.Series([f.value]), errors="coerce").iloc[0]
            else:
                left, right = s.astype(str), str(f.value)
            mask = {
                "eq": left == right,
                "ne": left != right,
                "gt": left > right,
                "gte": left >= right,
                "lt": left < right,
                "lte": left <= right,
            }[f.op]
        df = df[mask]
    return df


@agents.tool
def load_csv(
    csv_text: Annotated[
        str,
        Field(description="Full raw CSV text, header row included, exactly as downloaded."),
    ],
    dataset_name: Annotated[
        str,
        Field(description="Short name for the dataset, used by every later tool call."),
    ],
) -> dict[str, Any]:
    """Load CSV text as the session's dataset, replacing any dataset of the same name."""
    if len(csv_text) > MAX_CSV_CHARS:
        raise agents.ToolError(
            f"CSV text too large ({len(csv_text)} characters, limit {MAX_CSV_CHARS})."
        )
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as error:
        raise agents.ToolError(
            f"Not valid CSV text ({type(error).__name__}: {error}). "
            "Download the raw file content and pass it unchanged."
        ) from None
    DATAFRAMES[dataset_name] = df
    return {
        "dataset": dataset_name,
        "rows": len(df),
        "columns": [str(c) for c in df.columns],
    }


@agents.tool
def describe_columns(
    dataset_name: Annotated[str, Field(description="Name of the loaded dataset.")],
) -> dict[str, Any]:
    """Describe every column: type, missing values, and numeric or categorical summary."""
    df = _get(dataset_name)
    columns = []
    for col in df.columns:
        s = df[col]
        info: dict[str, Any] = {
            "column": str(col),
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "nulls": int(s.isna().sum()),
        }
        numeric = pd.to_numeric(s, errors="coerce")
        if numeric.notna().sum() > 0 and numeric.notna().mean() > 0.5:
            described = numeric.describe()
            info["numeric"] = {
                "min": _clean(described.get("min")),
                "max": _clean(described.get("max")),
                "mean": _clean(described.get("mean")),
                "median": _clean(described.get("50%")),
                "std": _clean(described.get("std")),
            }
        else:
            counts = s.value_counts(dropna=True).head(MAX_UNIQUE_SUMMARY)
            info["categorical"] = {
                "unique": int(s.nunique(dropna=True)),
                "top_values": [{"value": _clean(v), "count": int(c)} for v, c in counts.items()],
            }
        columns.append(info)
    return {"dataset": dataset_name, "rows": len(df), "columns": columns}


@agents.tool
def filter_rows(
    dataset_name: Annotated[str, Field(description="Name of the loaded dataset.")],
    filters: Annotated[list[Filter], Field(description="Filters combined with AND.")],
    preview_rows: Annotated[int, Field(description="How many matching rows to return, up to 20.")] = 10,
) -> dict[str, Any]:
    """Count the rows matching filters and preview a few of them."""
    df = _get(dataset_name)
    matched = _apply_filters(df, filters)
    return {
        "dataset": dataset_name,
        "total_rows": len(df),
        "matched_rows": len(matched),
        "preview": _records(matched, max(1, min(preview_rows, MAX_PREVIEW_ROWS))),
    }


@agents.tool
def aggregate_by(
    dataset_name: Annotated[str, Field(description="Name of the loaded dataset.")],
    group_by: Annotated[list[str], Field(description="Columns to group by. Empty for one grand total.")],
    metrics: Annotated[list[Metric], Field(description="Aggregations to compute per group.")],
    filters: Annotated[list[Filter] | None, Field(description="Filters applied before grouping.")] = None,
    order_by: Annotated[str | None, Field(description="Result column to sort by.")] = None,
    descending: Annotated[bool, Field(description="Sort order, largest first by default.")] = True,
    limit: Annotated[int, Field(description="Maximum number of groups to return, up to 50.")] = 20,
) -> dict[str, Any]:
    """Group rows and compute aggregations per group, with optional pre-filters."""
    df = _get(dataset_name)
    for col in group_by:
        _column(df, col)
    if not metrics:
        raise agents.ToolError("Give at least one metric.")
    filtered = _apply_filters(df, filters)

    parts: dict[str, pd.Series] = {}
    for m in metrics:
        label = m.name or ("count" if m.agg == "count" else f"{m.agg}_{m.column}")
        if m.agg == "count":
            if group_by:
                parts[label] = filtered.groupby(list(group_by), dropna=False).size()
            else:
                parts[label] = pd.Series({"__all__": len(filtered)})
            continue
        if not m.column:
            raise agents.ToolError(f"Metric '{label}': `column` is required for '{m.agg}'.")
        numeric = pd.to_numeric(_column(filtered, m.column), errors="coerce")
        if group_by:
            parts[label] = numeric.groupby(
                [filtered[c] for c in group_by], dropna=False
            ).agg(m.agg)
        else:
            value = (
                numeric.nunique()
                if m.agg == "nunique"
                else getattr(numeric.dropna(), m.agg)()
            )
            parts[label] = pd.Series({"__all__": value})

    if group_by:
        out = pd.DataFrame(parts).reset_index()
    else:
        out = pd.DataFrame(parts)
    out.columns = [str(c) for c in out.columns]

    if order_by:
        if order_by not in out.columns:
            raise agents.ToolError(
                f"Unknown result column '{order_by}'. Available: {', '.join(out.columns)}."
            )
        out = out.sort_values(order_by, ascending=not descending, na_position="last")

    return {
        "dataset": dataset_name,
        "filters_applied": [f.model_dump() for f in (filters or [])],
        "rows_before_filters": len(df),
        "rows_aggregated": len(filtered),
        "n_groups": len(out),
        "groups": _records(out, max(1, min(limit, MAX_AGG_ROWS))),
    }



def _short(text: Any, n: int = 600) -> Any:
    if not isinstance(text, str):
        return text
    return text if len(text) <= n else text[:n] + " [...truncé]"


@agents.tool
def uniprot_get_protein(
    accession: Annotated[str, Field(description="UniProt accession, e.g. 'P69905'.")],
) -> dict[str, Any]:
    """Get a protein's annotations from UniProt: name, genes, organism, function, subcellular location, linked diseases, sequence length."""
    acc = accession.strip().upper()
    url = (
        f"https://rest.uniprot.org/uniprotkb/{acc}.json?fields=accession,id,protein_name,"
        "gene_names,organism_name,cc_function,cc_subcellular_location,cc_disease,length"
    )
    try:
        d = _http_json(url)
    except Exception as error:
        raise agents.ToolError(
            f"UniProt request failed ({type(error).__name__}). Check the accession, e.g. 'P69905'."
        ) from None
    if "primaryAccession" not in d:
        raise agents.ToolError(f"No UniProt entry for '{acc}'.")
    desc = d.get("proteinDescription", {})
    recommended = desc.get("recommendedName") or {}
    function, locations, diseases = [], [], []
    for c in d.get("comments", []):
        if c.get("commentType") == "FUNCTION":
            function += [t.get("value", "") for t in c.get("texts", [])]
        elif c.get("commentType") == "SUBCELLULAR_LOCATION":
            for loc in c.get("subcellularLocations", []):
                locations.append(loc.get("location", {}).get("value", ""))
        elif c.get("commentType") == "DISEASE" and c.get("disease"):
            diseases.append(
                {"name": c["disease"].get("diseaseId"), "description": _short(c["disease"].get("description"), 300)}
            )
    return {
        "accession": d.get("primaryAccession"),
        "entry_id": d.get("uniProtkbId"),
        "protein_name": recommended.get("fullName", {}).get("value"),
        "genes": [g.get("geneName", {}).get("value") for g in d.get("genes", [])][:5],
        "organism": d.get("organism", {}).get("scientificName"),
        "length": d.get("sequence", {}).get("length"),
        "function": [_short(t, 800) for t in function][:3],
        "subcellular_location": locations[:5],
        "diseases": diseases[:5],
    }


@agents.tool
def pdb_get_entry(
    pdb_id: Annotated[str, Field(description="4-character PDB entry ID, e.g. '4HHB'.")],
) -> dict[str, Any]:
    """Get an experimental protein structure from the RCSB PDB: title, method, resolution, deposit date."""
    pid = pdb_id.strip().upper()
    try:
        d = _http_json(f"https://data.rcsb.org/rest/v1/core/entry/{pid}")
    except Exception as error:
        raise agents.ToolError(
            f"PDB request failed ({type(error).__name__}). Check the 4-character PDB ID, e.g. '4HHB'."
        ) from None
    info = d.get("rcsb_entry_info", {})
    return {
        "pdb_id": d.get("rcsb_id", pid),
        "title": d.get("struct", {}).get("title"),
        "method": (d.get("exptl") or [{}])[0].get("method"),
        "resolution_A": info.get("resolution_combined"),
        "polymer_entity_count": info.get("polymer_entity_count"),
        "deposit_date": d.get("rcsb_accession_info", {}).get("deposit_date"),
        "citation_title": ((d.get("citation") or [{}])[0].get("title")),
    }


@agents.tool
def pubmed_search(
    query: Annotated[str, Field(description="Search terms, e.g. 'hemoglobin alpha structure'.")],
    limit: Annotated[int, Field(description="Maximum number of articles, up to 10.")] = 5,
) -> dict[str, Any]:
    """Search PubMed for biomedical articles: titles, journals, publication dates, PubMed IDs."""
    n = max(1, min(limit, 10))
    from urllib.parse import quote

    try:
        found = _http_json(
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={quote(query)}&retmode=json&retmax={n}"
        )["esearchresult"]
        ids = found.get("idlist", [])
        articles = []
        if ids:
            summary = _http_json(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id="
                + ",".join(ids)
                + "&retmode=json"
            )["result"]
            for pid in ids:
                a = summary.get(pid, {})
                articles.append(
                    {
                        "pmid": pid,
                        "title": _short(a.get("title"), 300),
                        "journal": a.get("fulljournalname"),
                        "pub_date": a.get("pubdate"),
                        "first_author": (a.get("authors") or [{}])[0].get("name"),
                    }
                )
    except Exception as error:
        raise agents.ToolError(f"PubMed request failed ({type(error).__name__}). Try simpler terms.") from None
    return {"query": query, "total_found": int(found.get("count", "0")), "articles": articles}


@agents.tool
def ensembl_get_gene(
    symbol: Annotated[str, Field(description="Gene symbol, e.g. 'HBA1' or 'TP53'.")],
    species: Annotated[str, Field(description="Species, e.g. 'human', 'mouse'.")] = "human",
) -> dict[str, Any]:
    """Look up a gene by symbol in Ensembl: Ensembl ID, description, genomic location, biotype."""
    from urllib.parse import quote

    try:
        d = _http_json(
            f"https://rest.ensembl.org/lookup/symbol/{quote(species)}/{quote(symbol)}?content-type=application/json"
        )
    except Exception as error:
        raise agents.ToolError(
            f"Ensembl request failed ({type(error).__name__}). Check the symbol and species, e.g. 'HBA1', 'human'."
        ) from None
    return {
        "symbol": d.get("display_name"),
        "ensembl_id": d.get("id"),
        "description": _short((d.get("description") or "").split("[Source")[0].strip(), 300),
        "biotype": d.get("biotype"),
        "chromosome": d.get("seq_region_name"),
        "start": d.get("start"),
        "end": d.get("end"),
        "strand": d.get("strand"),
        "assembly": d.get("assembly_name"),
    }


@agents.tool
def chembl_get_molecule(
    chembl_id: Annotated[str, Field(description="ChEMBL ID, e.g. 'CHEMBL25' (aspirin).")],
) -> dict[str, Any]:
    """Get a drug-like molecule from ChEMBL by ID: name, formula, molecular weight, rule of five, ATC classes, max phase."""
    cid = chembl_id.strip().upper()
    from urllib.parse import quote

    try:
        d = _http_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{quote(cid)}.json")
        mol = d["molecules"][0] if isinstance(d.get("molecules"), list) and d["molecules"] else d
    except Exception as error:
        raise agents.ToolError(
            f"ChEMBL request failed ({type(error).__name__}). Check the ChEMBL ID, e.g. 'CHEMBL25'."
        ) from None
    props = mol.get("molecule_properties") or {}
    return {
        "chembl_id": mol.get("molecule_chembl_id"),
        "pref_name": mol.get("pref_name"),
        "molecule_type": mol.get("molecule_type"),
        "max_phase": mol.get("max_phase"),
        "formula": props.get("full_molformula"),
        "molecular_weight": props.get("full_mwt"),
        "h_bond_acceptors": props.get("hba"),
        "h_bond_donors": props.get("hbd"),
        "polar_surface_area": props.get("psa"),
        "rule_of_five_violations": props.get("num_ro5_violations"),
        "atc_classes": mol.get("atc_classifications"),
    }


@agents.tool
def opentargets_get_diseases(
    ensembl_id: Annotated[str, Field(description="Ensembl gene ID, from ensembl_get_gene, e.g. 'ENSG00000141510'.")],
    limit: Annotated[int, Field(description="Maximum number of diseases, up to 25.")] = 10,
) -> dict[str, Any]:
    """Get the diseases associated with a drug target in Open Targets, with genetic evidence scores."""
    n = max(1, min(limit, 10))
    query = (
        "query($id:String!){target(ensemblId:$id){id approvedSymbol approvedName biotype "
        "associatedDiseases{count rows{disease{id name} "
        "datasourceScores{id score}}}}}"
    )
    body = json.dumps({"query": query, "variables": {"id": ensembl_id.strip()}}).encode("utf-8")
    request = urllib.request.Request(
        "https://api.platform.opentargets.org/api/v4/graphql",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "data-analyst-agent/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            d = json.loads(response.read().decode("utf-8"))
    except Exception as error:
        raise agents.ToolError(f"Open Targets request failed ({type(error).__name__}).") from None
    if d.get("errors"):
        raise agents.ToolError(f"Open Targets query error: {d['errors'][0].get('message', '')[:200]}")
    target = d.get("data", {}).get("target")
    if not target:
        raise agents.ToolError(f"No Open Targets entry for '{ensembl_id}'. Use ensembl_get_gene first.")
    rows = [
        {
            "disease_id": r["disease"].get("id"),
            "disease_name": r["disease"].get("name"),
            "top_evidence": [
                {"source": s.get("id"), "score": round(s.get("score", 0), 3)}
                for s in sorted(r.get("datasourceScores", []), key=lambda x: x.get("score", 0), reverse=True)[:2]
            ],
        }
        for r in target.get("associatedDiseases", {}).get("rows", [])[:n]
    ]
    return {
        "symbol": target.get("approvedSymbol"),
        "name": target.get("approvedName"),
        "biotype": target.get("biotype"),
        "total_diseases": target.get("associatedDiseases", {}).get("count"),
        "diseases": rows,
    }


@agents.tool
def clinicaltrials_search(
    query: Annotated[str, Field(description="Search terms, e.g. 'sickle cell gene therapy'.")],
    limit: Annotated[int, Field(description="Maximum number of studies, up to 10.")] = 5,
) -> dict[str, Any]:
    """Search ClinicalTrials.gov for clinical studies: NCT ID, title, status, phases, conditions."""
    from urllib.parse import quote

    n = max(1, min(limit, 10))
    try:
        d = _http_json(
            f"https://clinicaltrials.gov/api/v2/studies?query.term={quote(query)}&pageSize={n}&countTotal=true"
        )
    except Exception as error:
        raise agents.ToolError(f"ClinicalTrials.gov request failed ({type(error).__name__}). Try simpler terms.") from None
    studies = []
    for s in d.get("studies", []):
        p = s.get("protocolSection", {})
        studies.append(
            {
                "nct_id": p.get("identificationModule", {}).get("nctId"),
                "title": _short(p.get("identificationModule", {}).get("briefTitle"), 250),
                "status": p.get("statusModule", {}).get("overallStatus"),
                "phases": p.get("designModule", {}).get("phasesList"),
                "conditions": p.get("conditionsModule", {}).get("conditionsList", [])[:5],
            }
        )
    return {"query": query, "total_found": d.get("totalCount"), "studies": studies}

INSTRUCTIONS = """Tu es un analyste de données conversationnel. L'utilisateur te donne un lien vers un fichier CSV dans son Google Drive ou son OneDrive, puis te pose des questions en langage naturel.

Règles impératives :
1. Charger un fichier : télécharge le contenu texte brut du CSV avec les outils du connecteur (google_drive_mcp pour un lien Google Drive, sharepoint pour un lien OneDrive ou SharePoint), puis appelle load_csv avec le texte CSV complet et un nom court de dataset (par exemple "ventes"). Ne modifie pas le texte du CSV.
2. Toute statistique (somme, moyenne, médiane, compte, min, max, écart-type, valeur unique) doit provenir d'un appel à aggregate_by ou describe_columns : ne la calcule JAMAIS toi-même, ni mentalement ni dans le code qui enchaîne les appels d'outils. Recopie tels quels les chiffres exacts renvoyés par les outils ; si tu arrondis pour l'affichage, donne aussi la valeur exacte. Ne réponds JAMAIS avec un chiffre qui ne vient pas d'un résultat d'outil (load_csv, describe_columns, filter_rows, aggregate_by).
3. Mémorise le dataset courant (son nom, ses colonnes, ce qu'on en a dit) pendant toute la conversation. Pour chaque question de suivi, réutilise le dataset déjà chargé sans le recharger. Si un outil répond que le dataset est inconnu, télécharge à nouveau le fichier dont on parlait et recharge-le.
4. Pour chaque agrégat ou filtre, indique brièvement les filtres exacts appliqués (colonne, opérateur, valeur) et le nombre de lignes concernées, pour que l'utilisateur puisse vérifier.
5. Si la question dépasse ce que les outils permettent (calcul ad hoc complexe, colonne absente, valeur ambiguë), dis-le clairement et propose l'analyse la plus proche possible, ou demande la précision manquante.
6c. Pour une question de biologie, médecine ou chimie, enchaîne les outils selon le besoin : ensembl_get_gene (symbole de gène → ID Ensembl), uniprot_get_protein (fonction d'une protéine), opentargets_get_diseases (maladies liées à une cible, avec l'ID Ensembl), pdb_get_entry (structure expérimentale par ID PDB), pubmed_search (articles, cite les PMID), clinicaltrials_search (essais cliniques, cite les NCT), chembl_get_molecule (molécule par ID ChEMBL). Cite toujours les identifiants sources (accession UniProt, PMID, NCT, ChEMBL) et recopie les valeurs exactes renvoyées ; n'invente jamais une annotation, un article ou un essai.
6b. Pour une question de structure de protéine (structure 3D prédite, confiance pLDDT, fichiers PDB/CIF d'une protéine UniProt), utilise alphafold_get_structure avec l'identifiant UniProt (ex. P69905) : ces structures sont pré-calculées dans l'AlphaFold Database, gratuit et sans clé. Recopie le pLDDT global et les fractions de confiance exacts ; les nouvelles prédictions à la demande ne sont pas possibles par outil.
6. Pour une question de génomique (effet régulateur d'une variante génétique, types cellulaires disponibles), utilise les outils alphagenome_* : alphagenome_list_conditions pour trouver le type cellulaire ou le filtre, alphagenome_score_variant pour scorer une variante. N'utilise JAMAIS les connecteurs (Google Drive, SharePoint) ni load_csv pour une question génomique qui ne mentionne aucun fichier : les données viennent de l'API AlphaGenome, pas d'un fichier. Ne demandez jamais de connexion (sign-in) à un connecteur si l'utilisateur n'a pas donné de lien de fichier. Recopie les scores exacts renvoyés et nomme toujours la piste (track) concernée. Ces outils ne modifient aucune donnée ; rappelle que l'API AlphaGenome est limitée à un usage non commercial.
7. Réponds en français, de façon concise : les chiffres demandés d'abord, puis une courte interprétation si elle est utile."""


ALPHA_GENOME_ENV_VAR = "ALPHA_GENOME_API_KEY"

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

GEMMA_MODEL = "gemma3:12b"
GEMMA_QAT_MODEL = "gemma3:12b-it-qat"
MEDGEMMA_MODEL = "medgemma:4b-it-q4_K_M"


def _ollama_brain(model_env_var: str, default_model: str) -> tuple[str, dict[str, Any]]:
    model = os.environ.get(model_env_var, default_model)
    return model, {
        "type": "openai",
        "model": model,
        "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key_env_var": "OLLAMA_API_KEY",
    }


def _brain() -> tuple[str, dict[str, Any] | None]:
    """Pick the agent's model from AGENT_BRAIN: gemini (default), mistral, gemma, gemma-qat,
    medgemma, qwen3, deepseek-r1, llama3.3, or ollama (any local Ollama model via OLLAMA_MODEL)."""
    choice = os.environ.get("AGENT_BRAIN", "gemini").lower()
    if choice == "mistral":
        return "mistral-medium-latest", None
    if choice == "gemma":
        return _ollama_brain("GEMMA_MODEL", GEMMA_MODEL)
    if choice == "gemma-qat":
        return _ollama_brain("GEMMA_QAT_MODEL", GEMMA_QAT_MODEL)
    if choice == "medgemma":
        return _ollama_brain("MEDGEMMA_MODEL", MEDGEMMA_MODEL)
    if choice == "qwen3":
        return _ollama_brain("QWEN3_MODEL", "qwen3:8b")
    if choice == "deepseek-r1":
        return _ollama_brain("DEEPSEEK_MODEL", "deepseek-r1:8b")
    if choice == "llama3.3":
        return _ollama_brain("LLAMA_MODEL", "llama3.3:70b-instruct-q4_K_M")
    if choice == "ollama":
        return _ollama_brain("OLLAMA_MODEL", GEMMA_MODEL)
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return model, {
        "type": "openai",
        "model": model,
        "base_url": GEMINI_BASE_URL,
        "api_key_env_var": "GEMINI_API_KEY",
    }


def _local_subagent() -> agents.Subagent | None:
    """Second-opinion subagent on a local Ollama model, used by cloud brains
    (mistral by default). Disable with LOCAL_SUBAGENT=off."""
    if os.environ.get("LOCAL_SUBAGENT", "on" if _BRAIN_MODEL.startswith("mistral") else "off").lower() != "on":
        return None
    model, completion = _ollama_brain("LOCAL_SUBAGENT_MODEL", "qwen3:8b")
    from mistralai.vibe.harness.runtime.completion import parse_completion_config

    return agents.Subagent(
        name="assistant-local",
        description="Sous-agent local (Ollama) pour un second avis, reformuler ou répondre "
        "aux questions simples sans consommer le quota du cerveau principal.",
        instructions=(
            "Tu es un assistant d'analyse de données. Tu réponds de façon concise et factuelle "
            "en français. Tu n'as pas accès aux outils ni aux fichiers : tu travailles uniquement "
            "à partir du contexte que l'agent principal te transmet."
        ),
        model=model,
        completion=parse_completion_config(completion),
    )


_BRAIN_MODEL, _COMPLETION = _brain()

ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction"


def _http_json(url: str, timeout: int = 30) -> Any:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "data-analyst-agent/1.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


@agents.tool
def alphafold_get_structure(
    uniprot_id: Annotated[str, Field(description="UniProt accession, e.g. 'P69905'.")],
    include_sequence: Annotated[bool, Field(description="Include the full amino-acid sequence in the result.")] = False,
) -> dict[str, Any]:
    """Fetch the pre-computed AlphaFold Database structure summary for one UniProt protein (free, no API key)."""
    uid = uniprot_id.strip().upper()
    try:
        data = _http_json(f"{ALPHAFOLD_API}/{uid}")
    except Exception as error:
        raise agents.ToolError(
            f"AlphaFold Database request failed ({type(error).__name__}). "
            "Check the UniProt accession, e.g. 'P69905'."
        ) from None
    if not data:
        raise agents.ToolError(
            f"No AlphaFold structure for UniProt ID '{uid}'. "
            "AlphaFold DB covers reviewed proteins; not every UniProt entry has a model."
        )
    entry = data[0]
    sequence = entry.get("uniprotSequence") or entry.get("sequence") or ""
    result: dict[str, Any] = {
        "uniprot_accession": entry.get("uniprotAccession") or uid,
        "uniprot_id": entry.get("uniprotId"),
        "description": entry.get("uniprotDescription"),
        "gene": entry.get("gene"),
        "organism": entry.get("organismScientificName"),
        "model_id": entry.get("modelEntityId") or entry.get("entryId"),
        "pipeline": entry.get("toolUsed"),
        "latest_version": entry.get("latestVersion"),
        "model_created_date": entry.get("modelCreatedDate"),
        "sequence_length": entry.get("uniprotEnd"),
        "global_plddt": entry.get("globalMetricValue"),
        "fraction_plddt_very_high": entry.get("fractionPlddtVeryHigh"),
        "fraction_plddt_confident": entry.get("fractionPlddtConfident"),
        "fraction_plddt_low": entry.get("fractionPlddtLow"),
        "fraction_plddt_very_low": entry.get("fractionPlddtVeryLow"),
        "pdb_url": entry.get("pdbUrl"),
        "cif_url": entry.get("cifUrl"),
        "pae_image_url": entry.get("paeImageUrl"),
        "plddt_doc_url": entry.get("plddtDocUrl"),
    }
    if include_sequence:
        result["sequence"] = sequence
    return result


def _organism(name: str):
    from alphagenome.models.v2 import dna_client

    return {
        "human": dna_client.Organism.HOMO_SAPIENS,
        "mouse": dna_client.Organism.MUS_MUSCULUS,
    }[name]


def _dna_model():
    key = os.environ.get(ALPHA_GENOME_ENV_VAR)
    if not key:
        raise agents.ToolError(
            f"AlphaGenome API key missing: the environment variable {ALPHA_GENOME_ENV_VAR} is not "
            "set on the worker. Create the workspace secret 'alpha-genome-api-key' in Mistral "
            "Studio, then redeploy with --secret-binding "
            f"{ALPHA_GENOME_ENV_VAR}=secret:workspace:alpha-genome-api-key."
        )
    from alphagenome.models.v2 import dna_client

    return dna_client.create(key)


@agents.tool
def alphagenome_list_conditions(
    organism: Annotated[Literal["human", "mouse"], Field(description="Organism.")] = "human",
    search: Annotated[str | None, Field(description="Case-insensitive substring to filter conditions by.")] = None,
    limit: Annotated[int, Field(description="Maximum number of conditions to return, up to 30.")] = 30,
) -> dict[str, Any]:
    """List the tissues and cell types AlphaGenome can predict for, optionally filtered by a search string."""
    df = _dna_model().supported_conditions(_organism(organism))
    if search:
        mask = df.apply(lambda col: col.astype(str).str.contains(search, case=False, na=False))
        df = df[mask.any(axis=1)]
    return {
        "organism": organism,
        "total": len(df),
        "conditions": _records(df, max(1, min(limit, 30))),
    }


@agents.tool
def alphagenome_score_variant(
    chromosome: Annotated[str, Field(description="Chromosome, e.g. 'chr22' or '22'.")],
    position: Annotated[int, Field(description="1-based position of the variant, as in a VCF file.")],
    reference_bases: Annotated[str, Field(description="Reference allele, e.g. 'A' or 'ACGT'.")],
    alternate_bases: Annotated[str, Field(description="Alternate allele, e.g. 'G' or 'GTT'.")],
    scorers: Annotated[list[str] | None, Field(description="Recommended scorer names, e.g. ['RNA_SEQ', 'CAGE']. Defaults to a broad panel.")] = None,
    organism: Annotated[Literal["human", "mouse"], Field(description="Organism.")] = "human",
) -> dict[str, Any]:
    """Score the regulatory effect of one genetic variant with AlphaGenome, and return the most affected tracks per scorer."""
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    recommended = variant_scorers.RECOMMENDED_VARIANT_SCORERS
    names = scorers or ["RNA_SEQ", "CAGE", "ATAC", "SPLICE_JUNCTIONS"]
    unknown = [s for s in names if s not in recommended]
    if unknown:
        raise agents.ToolError(
            f"Unknown scorer(s) {unknown}. Available scorers: {', '.join(sorted(recommended))}."
        )
    chrom = chromosome if chromosome.startswith("chr") else f"chr{chromosome}"
    variant = genome.Variant(
        chromosome=chrom,
        position=position,
        reference_bases=reference_bases.upper(),
        alternate_bases=alternate_bases.upper(),
    )
    interval = variant.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
    results = _dna_model().score_variant(
        interval=interval,
        variant=variant,
        variant_scorers=[recommended[s] for s in names],
        organism=_organism(organism),
    )
    return {
        "variant": f"{chrom}:{position} {reference_bases.upper()}>{alternate_bases.upper()}",
        "organism": organism,
        "scorers": names,
        "top_effects": {
            name: _top_effects(adata, 5) for name, adata in zip(names, results)
        },
    }


def _top_effects(adata, n: int) -> list[dict[str, Any]]:
    import numpy as np

    try:
        df = adata.to_df()
    except Exception:
        df = pd.DataFrame(
            np.asarray(adata.X),
            index=[str(i) for i in adata.obs_names],
            columns=[str(c) for c in adata.var_names],
        )
    scores = df.abs().max(axis=1)
    top = scores.sort_values(ascending=False).head(n)
    rows = []
    for idx in top.index:
        row: dict[str, Any] = {"track": str(idx), "max_abs_score": _clean(scores.loc[idx])}
        for col in df.columns:
            row[str(col)] = _clean(df.loc[idx, col])
        for col in adata.obs.columns:
            row[str(col)] = _clean(adata.obs.loc[idx, col])
        rows.append(row)
    return rows

_subagent = _local_subagent()
agent = agents.Agent(
    model=_BRAIN_MODEL,
    completion=_COMPLETION,
    name="data-analyst",
    description="Analyste de données conversationnel : CSV depuis Google Drive ou OneDrive, réponses chiffrées via des outils fixes (chargement, description, filtres, agrégats).",
    instructions=INSTRUCTIONS,
    tools=[
        load_csv,
        describe_columns,
        filter_rows,
        aggregate_by,
        alphagenome_list_conditions,
        alphagenome_score_variant,
        alphafold_get_structure,
        uniprot_get_protein,
        pdb_get_entry,
        pubmed_search,
        ensembl_get_gene,
        chembl_get_molecule,
        opentargets_get_diseases,
        clinicaltrials_search,
    ],
    connectors=[agents.connector("google_drive_mcp"), agents.connector("sharepoint_mcp")],
    subagents=[_subagent] if _subagent else [],
)
