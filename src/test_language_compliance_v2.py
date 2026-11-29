"""Unit tests for frozen Language-Compliance v2 criteria."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from language_compliance_v2 import classify_language_compliance  # noqa: E402


class TestLanguageComplianceV2(unittest.TestCase):
    def test_pure_numeric_is_compliant(self):
        res = classify_language_compliance("10", "bn", "Windows-এর?", "Windows 10 Xbox", "10")
        self.assertTrue(res["is_language_compliant"])
        self.assertEqual(res["compliance_subtype"], "numeric_or_allowed_symbol_only")

    def test_in_passage_technical_acronym_preserved_with_target_indic(self):
        res = classify_language_compliance(
            "கிளாஸ் I MHC மூலக்கூறுகள்",
            "ta",
            "எந்த மூலக்கூறு?",
            "கிளாஸ் I MHC மூலக்கூறுகளுடன் இணைக்கப்பட்ட γδ T செல்கள்",
            "கிளாஸ் I MHC மூலக்கூறுகள்",
        )
        self.assertTrue(res["is_language_compliant"])
        self.assertEqual(res["compliance_subtype"], "target_indic_plus_allowed_ascii")

    def test_verbatim_technical_phrase_from_passage_is_compliant(self):
        res = classify_language_compliance("Windows 10", "hi", "Windows किस?", "Windows 10 और Xbox", "10")
        self.assertTrue(res["is_language_compliant"])
        self.assertEqual(res["compliance_subtype"], "numeric_or_allowed_symbol_only")

    def test_english_translation_not_in_passage_is_drift(self):
        res = classify_language_compliance("William Pitt", "bn", "কে?", "উইলিয়াম পিট ছিলেন", "উইলিয়াম পিট")
        self.assertFalse(res["is_language_compliant"])
        self.assertEqual(res["compliance_category"], "ascii_english_drift")

    def test_mixed_indic_plus_unprompted_english_detected(self):
        res = classify_language_compliance(
            "विलियम पिट British commander थे", "hi", "कौन?", "विलियम पिट ने बढ़ाया", "विलियम पिट"
        )
        self.assertFalse(res["is_language_compliant"])
        self.assertEqual(res["compliance_category"], "mixed_target_with_unprompted_ascii")

    def test_extrinsic_script_or_ufffd_rejected(self):
        res = classify_language_compliance("வணக்கம் \ufffd", "ta", "?", "தமிழ்", "தமிழ்")
        self.assertFalse(res["is_language_compliant"])
        self.assertEqual(res["compliance_category"], "non_target_script_or_ufffd")

    def test_bengali_danda_punctuation_stays_pure_target(self):
        res = classify_language_compliance("উইলিয়াম পিট।", "bn", "কে?", "উইলিয়াম পিট।", "উইলিয়াম পিট")
        self.assertTrue(res["is_language_compliant"])
        self.assertEqual(res["compliance_subtype"], "target_indic_pure")


if __name__ == "__main__":
    unittest.main(verbosity=2)
