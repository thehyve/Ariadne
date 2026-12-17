import importlib.util
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from ariadne.evaluation.concept_selection_evaluator import evaluate
from ariadne.llm_mapping.llm_mapper import LlmMapper, split_predicate
from ariadne.utils.config import Config
from ariadne.utils.settings import ConceptFilterSettings, VerbatimMappingSettings
from ariadne.vector_search.parent_candidate_expander import merge_parent_candidates
from ariadne.verbatim_mapping.term_downloader import _create_query

_runner_path = Path(__file__).resolve().parents[1] / "sandbox" / "run_device_mapping.py"
_runner_spec = importlib.util.spec_from_file_location("run_device_mapping", _runner_path)
run_device_mapping = importlib.util.module_from_spec(_runner_spec)
_runner_spec.loader.exec_module(run_device_mapping)


def test_device_config_restricts_to_standard_device_concepts():
    config = Config("config_device_mapping.yaml")
    concept_filter = config.verbatim_mapping.filter

    assert concept_filter.domain_ids == ["Device"]
    assert concept_filter.standard_concept == ["S"]
    assert concept_filter.exclude_synonym_vocabularies == ["HCPCS", "NDC"]
    assert "NDC" not in concept_filter.vocabulary_ids
    assert "Physical Object" in concept_filter.concept_class_ids
    assert config.verbatim_mapping.preferred_vocabulary_ids[0] == "SNOMED"
    assert config.verbatim_mapping.terms_folder.endswith("terms_device_generic")
    assert config.term_cleaning.system_prompt
    assert len(config.llm_mapping.system_prompts) == 1
    assert "broadMatch: " in config.llm_mapping.system_prompts[0]
    assert config.hecate_search is not None
    assert config.hecate_search.filter.standard_concept == ["S"]
    assert config.hecate_search.filter.domain_ids == ["Device"]
    assert "AMP" not in concept_filter.concept_class_ids
    assert "AMP" in config.hecate_search.filter.concept_class_ids
    assert config.hecate_search.filter.vocabulary_ids is None


def test_download_query_skips_synonyms_of_excluded_vocabularies(monkeypatch):
    monkeypatch.setenv("VOCAB_SCHEMA", "main")
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE concept (concept_id INTEGER, concept_name TEXT, domain_id TEXT, vocabulary_id TEXT, "
            "concept_class_id TEXT, standard_concept TEXT, invalid_reason TEXT)"
        ))
        connection.execute(text("CREATE TABLE concept_synonym (concept_id INTEGER, concept_synonym_name TEXT)"))
        connection.execute(text(
            "INSERT INTO concept VALUES "
            "(1, 'Blood glucose testing strips', 'Device', 'SNOMED', 'Physical Object', 'S', NULL), "
            "(2, 'Blood glucose test strips, for dialysis, per 50', 'Device', 'HCPCS', 'HCPCS', 'S', NULL)"
        ))
        connection.execute(text(
            "INSERT INTO concept_synonym VALUES (1, 'Blood glucose test strip'), (2, 'Blood glucose test strips')"
        ))
    settings = VerbatimMappingSettings(
        filter=ConceptFilterSettings(domain_ids=["Device"], exclude_synonym_vocabularies=["HCPCS"])
    )

    with engine.connect() as connection:
        rows = connection.execute(_create_query(engine=engine, settings=settings)).fetchall()

    assert sorted((row.concept_id, row.term) for row in rows) == [
        (1, "Blood glucose test strip"),
        (1, "Blood glucose testing strips"),
        (2, "Blood glucose test strips, for dialysis, per 50"),
    ]


def test_device_runner_cleans_and_searches_with_both_vocabulary_scopes(tmp_path, monkeypatch):
    input_path = tmp_path / "devices.csv"
    input_path.write_text("source_code,source_term\n001,Device and accessories\n")
    config = Config("config_device_mapping.yaml")
    old_fingerprint = hashlib.sha256(input_path.read_bytes())
    old_fingerprint.update(json.dumps(config.to_dict(), sort_keys=True, default=str).encode("utf-8"))
    old_results = tmp_path / "sandbox/device_results" / f"devices-{old_fingerprint.hexdigest()[:12]}"
    old_results.mkdir(parents=True)
    (old_results / "verbatim_maps.csv").write_text("stale cache\n")
    old_index_fingerprint = hashlib.sha256(
        json.dumps(config.to_dict()["verbatim_mapping"], sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    monkeypatch.setattr(run_device_mapping.sys, "argv", ["run_device_mapping.py", str(input_path)])
    monkeypatch.setattr(run_device_mapping, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(run_device_mapping.TermCleaner, "_clean_terms_batch", lambda self, terms: terms)
    index_paths = []
    monkeypatch.setattr(
        run_device_mapping, "download_terms", lambda settings: index_paths.append(settings.verbatim_mapping_index_file)
    )

    class NoVerbatimMatches:
        def __init__(self, settings, term_normalizer):
            pass

        def map_terms(self, terms):
            return terms.assign(mapped_concept_id=-1, mapped_concept_name="")

    monkeypatch.setattr(run_device_mapping, "VocabVerbatimTermMapper", NoVerbatimMatches)
    monkeypatch.setattr(run_device_mapping, "DeviceTermNormalizer", lambda substrings: None)
    searches = []

    def search_term(searcher, term):
        searches.append((term, searcher.default_params.get("vocabulary_id")))
        return pd.DataFrame()

    monkeypatch.setattr(run_device_mapping.HecateConceptSearcher, "search_term", search_term)
    run_device_mapping.main()

    assert searches == [("Device and accessories", None), ("Device and accessories", "SNOMED")]
    assert old_index_fingerprint not in index_paths[0]
    result_files = list((tmp_path / "sandbox/device_results").glob("devices-*/final_mapped_terms.csv"))
    assert len(result_files) == 1
    first_result_file = result_files[0]
    results = pd.read_csv(first_result_file, dtype={"source_code": str})
    assert results[["source_code", "mapped_concept_id"]].to_dict("records") == [
        {"source_code": "001", "mapped_concept_id": -1}
    ]

    monkeypatch.setattr(run_device_mapping, "DEVICE_NORMALIZATION_VERSION", "next-version")
    run_device_mapping.main()
    assert len(list((tmp_path / "sandbox/device_results").glob("devices-*/final_mapped_terms.csv"))) == 2
    assert index_paths[0] != index_paths[1]

    input_path.write_text("source_code,source_term\n002,Other device\n")
    run_device_mapping.main()

    result_files = list((tmp_path / "sandbox/device_results").glob("devices-*/final_mapped_terms.csv"))
    assert len(result_files) == 3
    second_result_file = next(path for path in result_files if "002" in path.read_text())
    results = pd.read_csv(second_result_file, dtype={"source_code": str})
    assert results[["source_code", "source_term", "mapped_concept_id"]].to_dict("records") == [
        {"source_code": "002", "source_term": "Other device", "mapped_concept_id": -1}
    ]

    def changed_config(filename):
        config = Config(filename)
        config.term_cleaning = replace(config.term_cleaning, system_prompt="Changed prompt")
        return config

    monkeypatch.setattr(run_device_mapping, "Config", changed_config)
    run_device_mapping.main()
    assert len(list((tmp_path / "sandbox/device_results").glob("devices-*/final_mapped_terms.csv"))) == 4


def _candidates():
    return pd.DataFrame(
        {
            "source_code": ["A", "A", "B"],
            "source_term": ["Foley catheter female 18Ch", "Foley catheter female 18Ch", "Atrial lead"],
            "cleaned_term": ["Foley catheter female 18Ch", "Foley catheter female 18Ch", "Atrial lead"],
            "matched_concept_id": [11, 12, 21],
            "matched_concept_name": ["Foley catheter female 16Ch", "Foley catheter", "Atrial pacemaker lead"],
            "match_score": [0.9, 0.8, 0.95],
            "match_rank": [1, 2, 1],
        }
    )


def test_merge_parent_candidates_adds_missing_parents_with_source_columns():
    parents = pd.DataFrame(
        {
            "child_concept_id": [11, 21],
            "parent_concept_id": [12, 30],
            "parent_concept_name": ["Foley catheter", "Cardiac pacemaker lead"],
        }
    )

    result = merge_parent_candidates(_candidates(), parents)

    # Parent 12 is already a candidate for A, so only parent 30 is added for B
    assert len(result) == 4
    added = result.iloc[-1]
    assert added["source_code"] == "B"
    assert added["source_term"] == "Atrial lead"
    assert added["matched_concept_id"] == 30
    assert added["matched_concept_name"] == "Cardiac pacemaker lead"
    assert pd.isna(added["match_rank"])
    assert list(result.columns) == list(_candidates().columns)


def test_merge_parent_candidates_respects_max_rank_and_deduplicates():
    parents = pd.DataFrame(
        {
            "child_concept_id": [11, 12, 12],
            "parent_concept_id": [40, 40, 50],
            "parent_concept_name": ["Urinary catheter", "Urinary catheter", "Catheter"],
        }
    )

    result = merge_parent_candidates(_candidates(), parents, max_rank=1)

    # Only rank-1 candidate 11 is expanded, so parent 50 (of rank-2 candidate 12) is not added
    added = result.iloc[len(_candidates()):]
    assert added["matched_concept_id"].tolist() == [40]
    assert added["source_code"].tolist() == ["A"]


def test_merge_parent_candidates_without_parents_returns_input():
    parents = pd.DataFrame(columns=["child_concept_id", "parent_concept_id", "parent_concept_name"])

    result = merge_parent_candidates(_candidates(), parents)

    assert result.equals(_candidates())


def test_split_predicate():
    assert split_predicate("exactMatch: Same device.") == ("exactMatch", "Same device.")
    assert split_predicate("BroadMatch:Closest parent.") == ("broadMatch", "Closest parent.")
    assert split_predicate("noMatch: Not a device.") == ("noMatch", "Not a device.")
    assert split_predicate("No prefix here.") == (None, "No prefix here.")
    assert split_predicate(None) == (None, "")


def _write_gold_standard(tmp_path, source_id_column="source_concept_code"):
    gold_standard_file = tmp_path / "gs.csv"
    pd.DataFrame(
        {
            source_id_column: ["A", "B", "C"],
            "source_term": ["a", "b", "c"],
            "target_concept_id": [1, 2, 3],
            "target_concept_name": ["one", "two", "three"],
            "predicate": ["exactMatch", "broadMatch", "broadMatch"],
            "target_concept_id_b": [None, None, None],
            "target_concept_name_b": [None, None, None],
            "predicate_b": [None, None, None],
        }
    ).to_csv(gold_standard_file, index=False)
    return gold_standard_file


@pytest.mark.parametrize("gold_source_id_column", ["source_concept_code", "source_code"])
def test_evaluate_accepts_broad_matches_when_enabled(tmp_path, gold_source_id_column):
    gold_standard_file = _write_gold_standard(tmp_path, gold_source_id_column)
    results = pd.DataFrame(
        {
            "source_code": ["A", "B", "C"],
            "cleaned_term": ["a", "b", "c"],
            "mapped_concept_id": [1, 2, 3],
            "mapped_concept_name": ["one", "two", "three"],
            "map_predicate": ["exactMatch", "broadMatch", "exactMatch"],
        }
    )

    evaluation = evaluate(
        results.copy(),
        gold_standard_file=gold_standard_file,
        source_id_column="source_code",
        mapped_predicate_column="map_predicate",
        accept_broad_matches=True,
    )

    # C maps to the right concept, but claims an exact match where the gold standard has a broad match
    assert evaluation["is_correct"].tolist() == [True, True, False]
    assert evaluation["map_predicate"].tolist() == ["exactMatch", "broadMatch", "exactMatch"]


def test_evaluate_default_still_expects_no_match_for_broad_matches(tmp_path):
    gold_standard_file = _write_gold_standard(tmp_path)
    results = pd.DataFrame(
        {
            "source_code": ["A", "B", "C"],
            "cleaned_term": ["a", "b", "c"],
            "mapped_concept_id": [1, 2, -1],
            "mapped_concept_name": ["one", "two", "no_match"],
        }
    )

    evaluation = evaluate(results, gold_standard_file=gold_standard_file, source_id_column="source_code")

    assert evaluation["is_correct"].tolist() == [True, False, True]


def test_evaluate_requires_requested_predicate(tmp_path):
    results = pd.DataFrame({
        "source_code": ["A"], "cleaned_term": ["a"], "mapped_concept_id": [1],
        "mapped_concept_name": ["one"], "map_predicate": [None],
    })
    evaluation = evaluate(
        results, gold_standard_file=_write_gold_standard(tmp_path), source_id_column="source_code",
        mapped_predicate_column="map_predicate", accept_broad_matches=True,
    )
    assert not evaluation.iloc[0]["is_correct"]


def test_device_number_encoding_preserves_decimal_and_fraction():
    class Token:
        def __init__(self, value):
            self.lemma_ = value

    class FakeNlp:
        def __call__(self, value):
            return [Token(word) for word in value.split()]

        def pipe(self, values, **kwargs):
            return [self(value) for value in values]

    normalizer = run_device_mapping.DeviceTermNormalizer.__new__(run_device_mapping.DeviceTermNormalizer)
    normalizer.substrings_to_remove = []
    normalizer.nlp = FakeNlp()
    terms = ["Syringe 1/2 mL", "Syringe 1.2 mL", "Syringe 1 2 mL"]
    individual = [normalizer.normalize_term(term) for term in terms]
    assert len(set(individual)) == 3
    assert normalizer.normalize_terms(terms) == individual


def test_device_number_encoding_preserves_lens_power_signs():
    class Token:
        def __init__(self, value):
            self.lemma_ = value

    class FakeNlp:
        def __call__(self, value):
            return [Token(word) for word in value.split()]

        def pipe(self, values, **kwargs):
            return [self(value) for value in values]

    normalizer = run_device_mapping.DeviceTermNormalizer.__new__(run_device_mapping.DeviceTermNormalizer)
    normalizer.substrings_to_remove = []
    normalizer.nlp = FakeNlp()
    terms = ["Spectacle lens -2.0 D", "Spectacle lens +2.0 D", "Spectacle lens 2.0 D", "Spectacle lens −2.0 D"]
    individual = [normalizer.normalize_term(term) for term in terms]
    assert len(set(individual)) == len(terms)
    assert normalizer.normalize_terms(terms) == individual


def test_hecate_failure_stops_device_search(tmp_path, monkeypatch):
    config = Config("config_device_mapping.yaml")
    monkeypatch.setattr(run_device_mapping.HecateConceptSearcher, "search_term", lambda self, term: None)
    with pytest.raises(RuntimeError, match="Hecate search failed"):
        run_device_mapping._map_with_llm(config, _candidates().iloc[:1], tmp_path)
    assert not (tmp_path / "vector_search_results_combined.csv").exists()


@pytest.mark.parametrize("rationale,concept_id", [
    ("missing prefix", 11), ("noMatch: wrong", 11), ("exactMatch: wrong", -1),
])
def test_device_llm_rejects_invalid_predicates(tmp_path, monkeypatch, rationale, concept_id):
    config = Config("config_device_mapping.yaml")
    candidates = _candidates().iloc[:1].copy()
    candidates["matched_standard_concept"] = "S"
    candidates["matched_domain_id"] = "Device"
    candidates.to_csv(tmp_path / "vector_search_context.csv", index=False)
    candidates.to_csv(tmp_path / "vector_search_results_combined.csv", index=False)

    class FakeMapper:
        def __init__(self, settings, validate_final_response):
            assert settings.llm_mapper_responses_folder == str(tmp_path / "llm_responses")

        def get_total_cost(self):
            return 0

        def map_terms(self, rows, **kwargs):
            assert rows.iloc[0]["source_code"] == hashlib.sha256(b"A").hexdigest()
            return rows.assign(mapped_concept_id=concept_id, mapped_concept_name="name", mapped_rationale=rationale)

    monkeypatch.setattr(run_device_mapping, "LlmMapper", FakeMapper)
    with pytest.raises(ValueError, match="invalid predicate"):
        run_device_mapping._map_with_llm(config, candidates, tmp_path)


def test_device_llm_missing_result_is_failure(tmp_path, monkeypatch):
    config = Config("config_device_mapping.yaml")
    candidates = _candidates().iloc[:1].copy()
    candidates["matched_standard_concept"] = "S"
    candidates["matched_domain_id"] = "Device"
    candidates.to_csv(tmp_path / "vector_search_context.csv", index=False)
    candidates.to_csv(tmp_path / "vector_search_results_combined.csv", index=False)

    class FakeMapper:
        def __init__(self, settings, validate_final_response):
            pass

        def get_total_cost(self):
            return 0

        def map_terms(self, rows, **kwargs):
            return pd.DataFrame()

    monkeypatch.setattr(run_device_mapping, "LlmMapper", FakeMapper)
    with pytest.raises(RuntimeError, match="did not return a result"):
        run_device_mapping._map_with_llm(config, candidates, tmp_path)


def test_device_search_keeps_best_rank_and_local_device_domain(tmp_path, monkeypatch):
    config = Config("config_device_mapping.yaml")
    inputs = pd.DataFrame({"source_code": ["12/34"], "source_term": ["syringe"], "cleaned_term": ["syringe"]})
    candidates = inputs.assign(matched_concept_id=11, matched_concept_name="syringe", match_score=1, match_rank=15)
    generic = candidates.assign(match_rank=1)
    calls = iter([candidates, generic])
    monkeypatch.setattr(run_device_mapping.HecateConceptSearcher, "search_terms", lambda *args, **kwargs: next(calls))

    def expand(rows, **kwargs):
        assert rows["match_rank"].tolist() == [1]
        return rows

    monkeypatch.setattr(run_device_mapping, "add_parent_candidates", expand)
    monkeypatch.setattr(
        run_device_mapping, "add_concept_context",
        lambda rows, **kwargs: rows.assign(matched_standard_concept="S", matched_domain_id="Drug"),
    )
    assert run_device_mapping._map_with_llm(config, inputs, tmp_path).empty


def test_device_llm_preserves_unsafe_source_code(tmp_path, monkeypatch):
    config = Config("config_device_mapping.yaml")
    candidates = _candidates().iloc[:1].copy()
    candidates["source_code"] = "12/34"
    candidates["matched_standard_concept"] = "S"
    candidates["matched_domain_id"] = "Device"
    candidates.to_csv(tmp_path / "vector_search_context.csv", index=False)
    candidates.to_csv(tmp_path / "vector_search_results_combined.csv", index=False)

    class FakeMapper:
        def __init__(self, settings, validate_final_response):
            pass

        def get_total_cost(self):
            return 0

        def map_terms(self, rows, **kwargs):
            assert rows.iloc[0]["source_code"] == hashlib.sha256(b"12/34").hexdigest()
            return rows.assign(mapped_concept_id=11, mapped_concept_name="name", mapped_rationale="exactMatch: same")

    monkeypatch.setattr(run_device_mapping, "LlmMapper", FakeMapper)
    result = run_device_mapping._map_with_llm(config, candidates, tmp_path)
    assert result.iloc[0]["source_code"] == "12/34"


def test_runner_keeps_rows_with_empty_cleaned_terms(tmp_path, monkeypatch):
    input_path = tmp_path / "devices.csv"
    input_path.write_text("source_code,source_term\n1,Device\n2,Empty\n")
    monkeypatch.setattr(run_device_mapping.sys, "argv", ["run_device_mapping.py", str(input_path)])
    monkeypatch.setattr(run_device_mapping, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(run_device_mapping.TermCleaner, "_clean_terms_batch", lambda self, terms: ["Device", ""])
    monkeypatch.setattr(run_device_mapping, "download_terms", lambda settings: None)
    monkeypatch.setattr(run_device_mapping, "DeviceTermNormalizer", lambda substrings: None)

    class NoVerbatimMatches:
        def __init__(self, **kwargs):
            pass

        def map_terms(self, terms):
            return terms.assign(mapped_concept_id=-1, mapped_concept_name="")

    monkeypatch.setattr(run_device_mapping, "VocabVerbatimTermMapper", NoVerbatimMatches)
    monkeypatch.setattr(run_device_mapping.HecateConceptSearcher, "search_term", lambda self, term: pd.DataFrame())
    run_device_mapping.main()
    result_file = next((tmp_path / "sandbox/device_results").glob("*/final_mapped_terms.csv"))
    result = pd.read_csv(result_file, dtype={"source_code": str})
    assert set(result["source_code"]) == {"1", "2"}
    assert result.loc[result["source_code"] == "2", "mapped_concept_id"].iloc[0] == -1


def test_runner_rejects_conflicting_source_codes(tmp_path, monkeypatch):
    input_path = tmp_path / "devices.csv"
    input_path.write_text("source_code,source_term\n1,Device\n1,Other\n")
    monkeypatch.setattr(run_device_mapping.sys, "argv", ["run_device_mapping.py", str(input_path)])
    monkeypatch.setattr(run_device_mapping, "get_project_root", lambda: tmp_path)
    with pytest.raises(ValueError, match="only one source term"):
        run_device_mapping.main()


@pytest.mark.parametrize("response", [
    {"match_found": False, "concept_id": 11, "justification": "noMatch: none"},
    {"match_found": True, "concept_id": -1, "justification": "exactMatch: same"},
    {"match_found": True, "concept_id": 11, "justification": "noMatch: none"},
])
def test_device_response_rejects_contradictory_raw_fields(response):
    with pytest.raises(ValueError, match="invalid predicate"):
        run_device_mapping._validate_device_response(response)


def test_device_llm_validates_cached_raw_response(tmp_path):
    settings = replace(
        Config("config_device_mapping.yaml").llm_mapping,
        llm_mapper_responses_folder=str(tmp_path),
    )
    (tmp_path / "response_abc_s1.txt").write_text(
        '{"source_term":"device","match_found":false,"concept_id":11,"justification":"noMatch: none"}'
    )
    mapper = LlmMapper(settings, validate_final_response=run_device_mapping._validate_device_response)
    with pytest.raises(ValueError, match="invalid predicate"):
        mapper.map_term("device", source_id="abc", target_concepts=pd.DataFrame({
            "matched_concept_id": [11], "matched_concept_name": ["device"],
            "matched_domain_id": ["Device"], "matched_concept_class_id": ["Device"],
            "matched_vocabulary_id": ["SNOMED"], "matched_parents": [""],
            "matched_children": [""], "matched_synonyms": [""],
        }))
