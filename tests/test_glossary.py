import pytest

from rag.retrieval.glossary import bm25_tokens, load_glossary, matched_concepts

# canonical -> surface forms that must fire it
POSITIVE = {
    "parking_guidance": ["parking guidance", "Parking-Guidance", "PG - entry issue", "PG/PS - entry issue"],
    "occupancy_sensing_system": ["OSS", "occupancy sensing system", "occupancy-sensing"],
    "oss_connector": ["OSS connector", "occupancy sensing system connector"],
    "parksmart": ["parksmart", "PSM", "PS", "PS-2177"],
    "ps_setup_tool": ["PS Setup Tool", "PSM setup tool", "PARKSMART ( PS ) SETUP TOOL"],
    "garage_console": ["Garage Console"],
    "gate_master": ["Gate Master"],
    "exit_counting": ["exit counting"],
    "entry_counting": ["entry counting"],
    "power_over_ethernet": ["PoE", "POE", "power over ethernet", "power-over-ethernet"],
    "next_generation_guidance": ["NGG", "NGGPRO", "NXG", "next-gen guidance"],
    "field_service_engineer": ["FSE", "field service engineer"],
    "spotwatch": ["Spotwatch", "SPOTWATCH"],
    "bams": ["BAMS"],
    "lotview_dashboard": ["LotView", "LOTVIEW", "lotview dashboard", "LotView Dashboard"],
    "enterprise_setup_tool": ["EST", "enterprise setup tool"],
    "bay_display_unit": ["BDU", "BDU5", "BDU7", "BDU10", "BDU-10", "BDU 10", "BDU10H",
                         "bay display unit"],
    "bay_display_unit_10h": ["BDU10H", "BDU-10H", "BDU 10H"],
    "bay_control_board": ["BCB", "BCB2", "bay control board"],
    "magnetometer_module": ["MGM1001", "MGM3001", "magnetometer sensing module"],
}

# text that must NOT fire the given canonical token
NEGATIVE = [
    ("PROBDU10 unit", "bay_display_unit"),
    ("BDU10X", "bay_display_unit_10h"),
    ("Springfield, PG", "parking_guidance"),
    ("a lot view from the roof", "lotview_dashboard"),
    ("an ESTIMATE of the cost", "enterprise_setup_tool"),
    ("BCBX", "bay_control_board"),
    ("pg", "parking_guidance"),
    ("ps", "parksmart"),
]


def canon(text: str) -> set[str]:
    return set(matched_concepts(text))


def test_positive_table_covers_every_concept():
    assert set(POSITIVE) == set(load_glossary())


@pytest.mark.parametrize("canonical, text",
                         [(c, t) for c, texts in POSITIVE.items() for t in texts])
def test_alias_emits_canonical(canonical, text):
    assert canonical in canon(text), text


@pytest.mark.parametrize("text, canonical", NEGATIVE)
def test_negative_does_not_fire(text, canonical):
    assert canonical not in canon(text), text


def test_originals_are_kept_and_canonicals_appended():
    tokens = bm25_tokens("PG - BDU10H screen is blank")
    assert tokens[:4] == ["pg", "bdu10h", "screen", "blank"]  # originals first, stopword "is" dropped
    assert {"parking_guidance", "bay_display_unit", "bay_display_unit_10h"} <= set(tokens[4:])


def test_each_canonical_emitted_once_and_one_text_emits_several():
    tokens = bm25_tokens("PS PS PSM setup tool")
    assert tokens.count("parksmart") == 1
    assert "ps_setup_tool" in tokens


def test_negations_and_codes_survive_tokenizing():
    tokens = bm25_tokens("Sensor does not report, part 7K22-MGM3001 release 2.2.001")
    assert {"not", "7k22-mgm3001", "2.2.001", "magnetometer_module"} <= set(tokens)


def test_lotview_is_matched_case_sensitively():
    assert "lotview_dashboard" in bm25_tokens("LotView 1.4.2 upgrade")
    assert "lotview_dashboard" not in bm25_tokens("a lot view of the ramp")
