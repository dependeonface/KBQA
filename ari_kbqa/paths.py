from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
CONFIGS = ROOT / "configs"

# Data paths
CWQ_TEST_DATA = DATA / "CWQ" / "test_data_entries.json"
CWQ_EXTRACTED = DATA / "CWQ" / "CWQ_test_extracted.json"
WQSP_TEST_DATA = DATA / "WQSP" / "test_data_entries.json"
WQSP_EXTRACTED = DATA / "WQSP" / "WQSP_test_extracted.json"
NAMEDICT = DATA / "shared" / "namedict.json"
ONTOLOGY_DIR = DATA / "ontology"
DOMAIN_DICT = ONTOLOGY_DIR / "domain_dict"
FB_ROLES = ONTOLOGY_DIR / "fb_roles"
FB_TYPES = ONTOLOGY_DIR / "fb_types"
REVERSE_PROPERTIES = ONTOLOGY_DIR / "reverse_properties"

# Output paths
GENERATED_LF_DIR = OUTPUT / "generated_logical_form"
SEARCHED_RESULTS_DIR = OUTPUT / "searched_results"
EVALUATED_RESULTS_DIR = OUTPUT / "evaluated_results"
