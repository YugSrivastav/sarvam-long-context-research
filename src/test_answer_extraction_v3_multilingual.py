"""Comprehensive unit tests for multilingual Answer Extraction v3 across all 10 Indic languages + English."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_extraction_v3_multilingual import extract_answer_v3_multilingual  # noqa: E402

LANG_TEST_CASES = [
    ("bn", "নিউ রশেল", "উত্তর (নথিগুলো থেকে সংক্ষিপ্ত বাক্যাংশ): নিউ রশেল\nপ্রশ্ন: পরের প্রশ্ন", "[নথি dak-1]", "নথি test-grp-044"),
    ("gu", "વિલિયમ પિટ", "ઉત્તર (દસ્તાવેજોમાંથી સંક્ષિપ્ત શબ્દસમૂહ): વિલિયમ પિટ\n\nપ્રશ્ન: આગળ", "[દસ્તાવેજ dev-1]", "દસ્તાવેજ test-grp-044"),
    ("hi", "विलियम पिट", "उत्तर (दस्तावेज़ों से संक्षिप्त वाक्यांश): विलियम पिट\nप्रश्न: अगला प्रश्न", "[दस्तावेज़ dev-1]", "दस्तावेज़ test-grp-044"),
    ("kn", "ವಿಲಿಯಂ ಪಿಟ್", "ಉತ್ತರ (ದಾಖಲೆಗಳಿಂದ ಸಂಕ್ಷಿಪ್ತ ಪದಗುಚ್ಛ): ವಿಲಿಯಂ ಪಿಟ್\nಪ್ರಶ್ನೆ: ಮುಂದಿನ", "[ದಾಖಲೆ dev-1]", "ದಾಖಲೆ test-grp-044"),
    ("ml", "വില്യം പിറ്റ്", "ഉത്തരം (രേഖകളിൽ നിന്നുള്ള ഹ്രസ്വമായ വാക്യാംശം): വില്യം പിറ്റ്\nചോദ്യം: അടുത്ത", "[രേഖ dev-1]", "രേഖ test-grp-044"),
    ("mr", "विल्यम पिट", "उत्तर (दस्तऐवजांमधून संक्षिप्त शब्दसमूह): विल्यम पिट\nप्रश्न: पुढील", "[दस्तऐवज dev-1]", "दस्तऐवज test-grp-044"),
    ("or", "ୱିଲିୟମ୍ ପିଟ୍", "ଉତ୍ତର (ଦଲିଲଗୁଡ଼ିକରୁ ସଂକ୍ଷିಪ್ત ବାକ୍ୟାଂଶ): ୱିଲିୟମ୍ ପିଟ୍\nପ୍ରଶ୍ନ: ପରବର୍ତ୍ତୀ", "[ଦଲିଲ dev-1]", "ଦଲିଲ test-grp-044"),
    ("pa", "ਵਿਲੀਅਮ ਪਿਟ", "ਜਵਾਬ (ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚੋਂ ਸੰਖੇਪ ਵਾਕੰਸ਼): ਵਿਲੀਅਮ ਪਿਟ\nਸਵਾਲ: ਅਗਲਾ", "[ਦਸਤਾਵੇਜ਼ dev-1]", "ਦਸਤਾਵੇਜ਼ test-grp-044"),
    ("ta", "வில்லியம் பிட்", "பதில் (ஆவணங்களிலிருந்து சுருக்கமான சொற்றொடர்): வில்லியம் பிட்\nகேள்வி: அடுத்த", "[ஆவணம் dev-1]", "ஆவணம் test-grp-044"),
    ("te", "విలియం పిట్", "సమాధానం (పత్రాల నుండి సంక్షిప్త పదబంధం): విలియం పిట్\nప్రశ్న: తదుపరి", "[పత్రం dev-1]", "పత్రం test-grp-044"),
]


class TestAnswerExtractionV3Multilingual(unittest.TestCase):
    def test_all_10_languages_answer_and_question_boundaries(self) -> None:
        for lc, expected, raw, bracket_hdr, unbracket_hdr in LANG_TEST_CASES:
            with self.subTest(lang=lc):
                r1 = extract_answer_v3_multilingual(raw, 24)
                self.assertEqual(r1["extracted_answer"], expected)
                self.assertFalse(r1["is_malformed_or_ambiguous"])
                self.assertIn("stripped_leading_answer_label", r1["extraction_flags"])
                self.assertIn("truncated_at_structural_marker", r1["extraction_flags"])

                r2 = extract_answer_v3_multilingual(f"  {expected} {unbracket_hdr}: ...", 30)
                self.assertEqual(r2["extracted_answer"], expected)
                self.assertFalse(r2["is_malformed_or_ambiguous"])

                r3 = extract_answer_v3_multilingual(bracket_hdr, 12)
                self.assertEqual(r3["extracted_answer"], "")
                self.assertTrue(r3["is_malformed_or_ambiguous"])
                self.assertIn("starts_with_structural_marker", r3["extraction_flags"])

    def test_inst_and_closing_inst_handling(self) -> None:
        r_good = extract_answer_v3_multilingual("[INST] [/INST] న్యూ రోషెల్\n[Document test-grp-010]", 25)
        self.assertEqual(r_good["extracted_answer"], "న్యూ రోషెల్")
        self.assertIn("stripped_leading_inst_marker", r_good["extraction_flags"])
        self.assertFalse(r_good["is_malformed_or_ambiguous"])

        r_bad = extract_answer_v3_multilingual("[/INST] [INST]", 6)
        self.assertEqual(r_bad["extracted_answer"], "")
        self.assertTrue(r_bad["is_malformed_or_ambiguous"])

    def test_unicode_replacement_character_flags(self) -> None:
        r = extract_answer_v3_multilingual("குறிப்பிட்ட பதில் \ufffd", 64)
        self.assertIn("has_ufffd_raw", r["extraction_flags"])
        self.assertIn("has_ufffd_extracted", r["extraction_flags"])
        # Extracted span cleaned of trailing structural blocks; replacement flag tracked
        self.assertFalse(r["is_malformed_or_ambiguous"])

    def test_leading_and_internal_newlines(self) -> None:
        r = extract_answer_v3_multilingual("\n  1896\nExtra explanation line", 18)
        self.assertEqual(r["extracted_answer"], "1896")
        self.assertIn("had_leading_newline", r["extraction_flags"])
        self.assertIn("had_internal_newline", r["extraction_flags"])
        self.assertFalse(r["is_malformed_or_ambiguous"])

    def test_preserves_technical_terms_and_ordinary_prose_document_noun(self) -> None:
        r = extract_answer_v3_multilingual("Class I MHC molecules (Article 370 Document)", 22)
        self.assertEqual(r["extracted_answer"], "Class I MHC molecules (Article 370 Document)")
        self.assertFalse(r["is_malformed_or_ambiguous"])

    def test_long_unstopped_span_diagnostic_only_and_repetitive_loop_rejected(self) -> None:
        prose = "यह उत्तर सत्रह शब्दों से अधिक लंबा एक वैध वाक्य है जो ऐतिहासिक घटना बताता है"
        r_long = extract_answer_v3_multilingual(prose, 64)
        self.assertIn("long_unstopped_span", r_long["extraction_flags"])
        self.assertFalse(r_long["is_malformed_or_ambiguous"])

        r_loop = extract_answer_v3_multilingual("एक, एक, एक, एक, एक, एक", 64)
        self.assertIn("repetitive_loop", r_loop["extraction_flags"])
        self.assertTrue(r_loop["is_malformed_or_ambiguous"])


    def test_odia_nfd_and_gurmukhi_variant_boundaries(self) -> None:
        # Odia precomposed/NFD ଦଲିଲଗୁଡ଼ିକ vs ଦଲିଲଗୁଡ଼ିକ + Gurmukhi without pair-bindi
        r_or = extract_answer_v3_multilingual("ଉତ୍ତର\nଦଲିଲଗୁଡ଼ିକ: ...", 12)
        self.assertEqual(r_or["extracted_answer"], "ଉତ୍ତର")
        self.assertIn("truncated_at_structural_marker", r_or["extraction_flags"])

        r_pa = extract_answer_v3_multilingual("ਦਸਤਾਵੇਜ test-grp-010:", 10)
        self.assertEqual(r_pa["extracted_answer"], "")
        self.assertIn("starts_with_structural_marker", r_pa["extraction_flags"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
