import pandas as pd
import pytest
from src.config import load_config
from src.text_branch.matcher import extract_composition

@pytest.fixture
def cfg():
    return load_config()

@pytest.fixture
def ref_db():
    return pd.read_csv("data/reference_db.csv")

def test_exact_paracetamol(cfg, ref_db):
    """Test if 'Paracetamol Tablets IP' extracts correctly."""
    text = "Paracetamol Tablets IP 500mg"
    result = extract_composition(text, ref_db, cfg)
    assert "paracetamol" in result["ingredients"], f"Failed to find paracetamol in: {text}"
    assert result["category"] == "fever"

def test_ocr_typo_paracetamol(cfg, ref_db):
    """Test if a common OCR typo (paracetmol) still works."""
    text = "PARACETMOL 500mg"
    result = extract_composition(text, ref_db, cfg)
    assert "paracetamol" in result["ingredients"]

def test_concatenated_paracetamol(cfg, ref_db):
    """Test if OCR missing spaces (paracetamoltablets) works."""
    text = "PARACETAMOLTABLETS IP"
    result = extract_composition(text, ref_db, cfg)
    assert "paracetamol" in result["ingredients"]

def test_combination_ibuprofen(cfg, ref_db):
    """Test multi-ingredient extraction."""
    text = "Ibuprofen and Paracetamol Tablets"
    result = extract_composition(text, ref_db, cfg)
    assert "ibuprofen" in result["ingredients"]
    assert "paracetamol" in result["ingredients"]

def test_completely_unrelated_text(cfg, ref_db):
    """Test that random text yields no ingredients."""
    text = "Keep out of reach of children. Store below 30C."
    result = extract_composition(text, ref_db, cfg)
    assert len(result["ingredients"]) == 0
