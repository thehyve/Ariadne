"""
Maps source device terms to standard OMOP concepts in the Device domain.

Mapping policy:
- Only standard concepts are accepted.
- Concepts are as specific as possible: an exact match is preferred, otherwise the closest higher-level concept is used
  (recorded with map_predicate "broadMatch").

Usage:
    python run_device_mapping.py [input_csv] [gold_standard_csv]

The input CSV must have the columns source_code and source_term. The optional gold standard CSV follows
data/gold_standards/exact_matching_gs.csv, using "exactMatch" or "broadMatch" as predicates. It also accepts
the legacy source_code column in place of source_concept_code.
"""

import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ariadne.evaluation.concept_selection_evaluator import evaluate
from ariadne.llm_mapping import LlmMapper
from ariadne.llm_mapping.concept_context_retriever import add_concept_context
from ariadne.llm_mapping.llm_mapper import split_predicate
from ariadne.term_cleanup.term_cleaner import TermCleaner
from ariadne.utils.config import Config
from ariadne.utils.utils import get_project_root
from ariadne.vector_search.hecate_concept_searcher import HecateConceptSearcher
from ariadne.vector_search.parent_candidate_expander import add_parent_candidates
from ariadne.verbatim_mapping.term_downloader import download_terms
from ariadne.verbatim_mapping.term_normalizer import TermNormalizer
from ariadne.verbatim_mapping.vocab_verbatim_term_mapper import VocabVerbatimTermMapper

DEVICE_TERM_COLUMN = "source_term"
DEVICE_CODE_COLUMN = "source_code"
MATCHED_CONCEPT_ID_COLUMN = "matched_concept_id"
EXACT_MATCH = "exactMatch"
LLM_OUTPUT_COLUMNS = [
    DEVICE_CODE_COLUMN,
    DEVICE_TERM_COLUMN,
    "cleaned_term",
    "mapped_concept_id",
    "mapped_concept_name",
    "map_predicate",
    "mapped_rationale",
]

# Generic SNOMED device concepts are searched separately, because product-level concepts (NDC, dm+d) with near-identical
# names can otherwise crowd them out of the candidate list. They are the closest higher-level concepts for many products.
GENERIC_VOCABULARY_IDS = ["SNOMED"]

# Only the direct parents of candidates up to this rank are added as extra (higher-level) candidates.
PARENT_EXPANSION_MAX_RANK = 10
DEVICE_NORMALIZATION_VERSION = "signed-numbers-v3"


class DeviceTermNormalizer(TermNormalizer):
    @staticmethod
    def _encode_numbers(term: str) -> str:
        return re.sub(
            r"[+\-−]?(?:\d+(?:[.,/]\d+)*|[.,]\d+)",
            lambda match: "ariadnenumber" + match.group().encode("utf-8").hex() + "end",
            term,
        )

    def normalize_term(self, term: str) -> str:
        return super().normalize_term(self._encode_numbers(term))

    def normalize_terms(self, terms: list[str], batch_size: int = 1000, n_process: int = 4) -> list[str]:
        return super().normalize_terms([self._encode_numbers(term) for term in terms], batch_size, n_process)


def _validate_device_response(response: dict) -> None:
    predicate, _ = split_predicate(response.get("justification"))
    concept_id = response.get("concept_id")
    match_found = response.get("match_found")
    if not (
        (match_found is False and concept_id == -1 and predicate == "noMatch")
        or (
            match_found is True and isinstance(concept_id, int) and not isinstance(concept_id, bool)
            and concept_id > 0 and predicate in ("exactMatch", "broadMatch")
        )
    ):
        raise ValueError("LLM returned an invalid predicate or concept ID.")


def _map_with_llm(config: Config, unmatched_terms: pd.DataFrame, results_folder: Path) -> pd.DataFrame:
    if unmatched_terms.empty:
        return pd.DataFrame(columns=LLM_OUTPUT_COLUMNS)

    # Embedding vector search, once over all device vocabularies and once over generic SNOMED device concepts only
    vector_search_results_file = results_folder / "vector_search_results_combined.csv"
    if vector_search_results_file.exists():
        vector_search_results = pd.read_csv(vector_search_results_file, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded vector search results from file.")
    else:
        search_settings = config.hecate_search
        if search_settings is None:
            raise ValueError("Device mapping requires hecate_search settings.")
        all_vocabulary_searcher = HecateConceptSearcher(search_settings)
        generic_searcher = HecateConceptSearcher(
            replace(search_settings, filter=replace(search_settings.filter, vocabulary_ids=GENERIC_VOCABULARY_IDS))
        )
        all_vocabulary_results = all_vocabulary_searcher.search_terms(
            unmatched_terms, term_column="cleaned_term", raise_on_failure=True
        )
        generic_results = generic_searcher.search_terms(
            unmatched_terms, term_column="cleaned_term", raise_on_failure=True
        )
        vector_search_results = pd.concat([all_vocabulary_results, generic_results], ignore_index=True)
        if vector_search_results.empty:
            return pd.DataFrame(columns=LLM_OUTPUT_COLUMNS)
        vector_search_results = vector_search_results.sort_values("match_rank", kind="stable").drop_duplicates(
            subset=[DEVICE_CODE_COLUMN, MATCHED_CONCEPT_ID_COLUMN]
        )

        # Add direct parents of the top candidates, so a closest higher-level concept is available to the LLM
        vector_search_results = add_parent_candidates(
            vector_search_results,
            source_id_column=DEVICE_CODE_COLUMN,
            max_rank=PARENT_EXPANSION_MAX_RANK,
            domain_ids=search_settings.filter.domain_ids,
        )
        vector_search_results = vector_search_results.sort_values(
            by=[DEVICE_CODE_COLUMN, "match_rank"], na_position="last"
        ).reset_index(drop=True)
        vector_search_results.to_csv(vector_search_results_file, index=False)

    # Add concept context, and drop any candidate that is not a standard concept
    context_file_name = results_folder / "vector_search_context.csv"
    if context_file_name.exists():
        vector_search_results_context = pd.read_csv(context_file_name, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded vector search context from file.")
    else:
        vector_search_results_context = add_concept_context(
            vector_search_results,
            add_standard_concept=True,
            add_parents=config.llm_mapping.context.include_target_parents,
            add_children=config.llm_mapping.context.include_target_children,
            add_synonyms=config.llm_mapping.context.include_target_synonyms,
        )
        # Hecate may run on a different vocabulary release than the local database
        missing_in_database = vector_search_results_context["matched_standard_concept"].isna()
        if missing_in_database.any():
            missing_concept_ids = vector_search_results_context.loc[missing_in_database, MATCHED_CONCEPT_ID_COLUMN]
            print(
                f"Warning: dropping {missing_in_database.sum()} candidates ({missing_concept_ids.nunique()} unique "
                "concepts) that are not in the vocabulary database."
            )
        vector_search_results_context = vector_search_results_context[
            (vector_search_results_context["matched_standard_concept"] == "S")
            & (vector_search_results_context["matched_domain_id"] == "Device")
        ]
        vector_search_results_context.to_csv(context_file_name, index=False)

    # LLM selection: exact match, otherwise closest higher-level concept
    if vector_search_results_context.empty:
        return pd.DataFrame(columns=LLM_OUTPUT_COLUMNS)
    llm_mapper = LlmMapper(
        settings=replace(config.llm_mapping, llm_mapper_responses_folder=str(results_folder / "llm_responses")),
        validate_final_response=_validate_device_response,
    )
    vector_search_results_context = vector_search_results_context.copy()
    id_lookup = {
        hashlib.sha256(code.encode("utf-8")).hexdigest(): code
        for code in vector_search_results_context[DEVICE_CODE_COLUMN].unique()
    }
    vector_search_results_context[DEVICE_CODE_COLUMN] = vector_search_results_context[DEVICE_CODE_COLUMN].map(
        lambda code: hashlib.sha256(code.encode("utf-8")).hexdigest()
    )
    mapped_terms = llm_mapper.map_terms(
        vector_search_results_context,
        source_id_column=DEVICE_CODE_COLUMN,
        source_term_column=DEVICE_TERM_COLUMN,
    )
    print(f"Total LLM cost: ${llm_mapper.get_total_cost():.6f}")
    expected_ids = set(id_lookup)
    actual_ids = set(mapped_terms[DEVICE_CODE_COLUMN]) if not mapped_terms.empty else set()
    if expected_ids != actual_ids:
        raise RuntimeError("LLM mapping did not return a result for every candidate-bearing source.")
    mapped_terms[DEVICE_CODE_COLUMN] = mapped_terms[DEVICE_CODE_COLUMN].map(id_lookup)
    predicates_and_rationales = mapped_terms["mapped_rationale"].apply(split_predicate)
    mapped_terms["map_predicate"] = [predicate for predicate, _ in predicates_and_rationales]
    mapped_terms["mapped_rationale"] = [rationale for _, rationale in predicates_and_rationales]
    invalid = (
        ((mapped_terms["mapped_concept_id"] == -1) & (mapped_terms["map_predicate"] != "noMatch"))
        | ((mapped_terms["mapped_concept_id"] != -1) & ~mapped_terms["map_predicate"].isin(["exactMatch", "broadMatch"]))
    )
    if invalid.any():
        raise ValueError("LLM returned an invalid predicate for a mapped concept.")
    mapped_terms.loc[mapped_terms["mapped_concept_id"] == -1, "map_predicate"] = None
    mapped_terms.to_csv(results_folder / "llm_mapped_terms.csv", index=False)
    return mapped_terms


def main() -> None:
    config = Config("config_device_mapping.yaml")
    project_root = get_project_root()
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else project_root / "sandbox" / "device_terms_example.csv"
    gold_standard_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    fingerprint = hashlib.sha256(input_path.read_bytes())
    fingerprint.update(json.dumps(config.to_dict(), sort_keys=True, default=str).encode("utf-8"))
    fingerprint.update(DEVICE_NORMALIZATION_VERSION.encode("utf-8"))
    input_fingerprint = fingerprint.hexdigest()[:12]
    results_folder = project_root / "sandbox" / "device_results" / f"{input_path.stem}-{input_fingerprint}"
    results_folder.mkdir(parents=True, exist_ok=True)

    # Load input file and make unique
    source_terms = pd.read_csv(input_path, dtype={DEVICE_CODE_COLUMN: str})
    unique_terms = (
        source_terms.loc[:, [DEVICE_CODE_COLUMN, DEVICE_TERM_COLUMN]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if unique_terms[DEVICE_CODE_COLUMN].isna().any():
        raise ValueError("Source codes must not be missing.")
    if unique_terms[DEVICE_CODE_COLUMN].duplicated().any():
        raise ValueError("Each source code must have only one source term.")

    # Clean terms
    cleaned_terms_file = results_folder / "cleaned_terms.csv"
    if cleaned_terms_file.exists():
        cleaned_terms = pd.read_csv(cleaned_terms_file, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded cleaned terms from file.")
    else:
        term_cleaner = TermCleaner(config.term_cleaning)
        cleaned_terms = term_cleaner.clean_terms(
            unique_terms.assign(source_vocabulary_id=""),
            term_column=DEVICE_TERM_COLUMN,
            code_column=DEVICE_CODE_COLUMN,
        ).drop(columns="source_vocabulary_id")
        print(f"Total LLM cost: ${term_cleaner.get_total_cost():.6f}")
        cleaned_terms.to_csv(cleaned_terms_file, index=False)

    # Verbatim matching (the term index only contains standard concepts)
    verbatim_match_file = results_folder / "verbatim_maps.csv"
    if verbatim_match_file.exists():
        verbatim_matches = pd.read_csv(verbatim_match_file, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded verbatim matches from file.")
    else:
        if cleaned_terms.empty:
            verbatim_matches = cleaned_terms.assign(mapped_concept_id=pd.Series(dtype=int), mapped_concept_name="")
        else:
            verbatim_fingerprint = hashlib.sha256(
                (
                    json.dumps(config.to_dict()["verbatim_mapping"], sort_keys=True, default=str)
                    + DEVICE_NORMALIZATION_VERSION
                ).encode("utf-8")
            ).hexdigest()[:12]
            terms_path = Path(config.verbatim_mapping.terms_folder)
            index_path = Path(config.verbatim_mapping.verbatim_mapping_index_file)
            verbatim_settings = replace(
                config.verbatim_mapping,
                terms_folder=str(terms_path.with_name(f"{terms_path.name}-{verbatim_fingerprint}")),
                verbatim_mapping_index_file=str(
                    index_path.with_name(f"{index_path.stem}-{verbatim_fingerprint}{index_path.suffix}")
                ),
            )
            download_terms(settings=verbatim_settings)
            verbatim_mapper = VocabVerbatimTermMapper(
                settings=verbatim_settings,
                term_normalizer=DeviceTermNormalizer(config.verbatim_mapping.substrings_to_remove),
            )
            verbatim_matches = verbatim_mapper.map_terms(cleaned_terms.copy())
        verbatim_matches.to_csv(verbatim_match_file, index=False)

    unmatched_terms = cleaned_terms[
        cleaned_terms[DEVICE_CODE_COLUMN].isin(
            verbatim_matches[DEVICE_CODE_COLUMN][verbatim_matches["mapped_concept_id"] == -1]
        )
    ]

    mapped_terms = _map_with_llm(config, unmatched_terms, results_folder)

    # Combine verbatim matches and LLM matches
    # First take all verbatim matches that were successful
    final_mapped_terms = verbatim_matches[verbatim_matches["mapped_concept_id"] != -1][
        [
            DEVICE_CODE_COLUMN,
            DEVICE_TERM_COLUMN,
            "cleaned_term",
            "mapped_concept_id",
            "mapped_concept_name",
        ]
    ].copy()
    final_mapped_terms["map_predicate"] = EXACT_MATCH
    final_mapped_terms["map_method"] = "verbatim"

    # Then add the LLM matches (for the terms that were not verbatim matched)
    llm_mapped_terms_filtered = mapped_terms[LLM_OUTPUT_COLUMNS].copy()
    llm_mapped_terms_filtered["map_method"] = "llm"

    # Terms without any standard device candidate (e.g. because they are not a device) are reported as no match
    unmapped_terms = unique_terms.merge(
        cleaned_terms[[DEVICE_CODE_COLUMN, "cleaned_term"]], on=DEVICE_CODE_COLUMN, how="left"
    )
    unmapped_terms = unmapped_terms[
        ~unmapped_terms[DEVICE_CODE_COLUMN].isin(final_mapped_terms[DEVICE_CODE_COLUMN])
        & ~unmapped_terms[DEVICE_CODE_COLUMN].isin(llm_mapped_terms_filtered[DEVICE_CODE_COLUMN])
    ].copy()
    unmapped_terms["mapped_concept_id"] = -1
    unmapped_terms["mapped_concept_name"] = "no_match"
    unmapped_terms["map_method"] = "none"
    final_mapped_terms = pd.concat(
        [final_mapped_terms, llm_mapped_terms_filtered, unmapped_terms], ignore_index=True
    )
    final_mapped_terms.to_csv(results_folder / "final_mapped_terms.csv", index=False)
    print(final_mapped_terms.groupby(["map_method", "map_predicate"], dropna=False).size())

    # Evaluate
    if gold_standard_path is not None:
        final_evaluation_results = evaluate(
            final_mapped_terms,
            gold_standard_file=gold_standard_path,
            source_id_column=DEVICE_CODE_COLUMN,
            mapped_predicate_column="map_predicate",
            accept_broad_matches=True,
        )
        final_evaluation_results.to_csv(results_folder / "final_evaluation.csv", index=False)
        print(f"Accuracy: {final_evaluation_results['is_correct'].mean():.3f}")


if __name__ == "__main__":
    main()
