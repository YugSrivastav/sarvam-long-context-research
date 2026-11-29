"""Unit tests for 10-language Script, Language-Uncertainty & Code-Mixing Compliance Scorer (v3)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from language_compliance_v3_10lang import classify_language_compliance_10lang  # noqa: E402

PURE_SAMPLES_10 = [
    ("bn", "ব্রিটিশ সাম্রাজ্য", "সাম্রাজ্য কি?", "প্যাসেজ", "ব্রিটিশ সাম্রাজ্য"),
    ("gu", "બ્રિટિશ સામ્રાજ્ય", "સામ્રાજ્ય શું?", "પૅસેજ", "બ્રિટિશ સામ્રાજ્ય"),
    ("hi", "यह ब्रिटिश साम्राज्य था", "क्या था?", "गद्यांश", "ब्रिटिश साम्राज्य"),
    ("kn", "ಬ್ರಿಟಿಷ್ ಸಾಮ್ರಾಜ್ಯ", "ಯಾವುದು?", "ಪಠ್ಯ", "ಬ್ರಿಟಿಷ್ ಸಾಮ್ರಾಜ್ಯ"),
    ("ml", "ബ്രിട്ടീഷ് സാമ്രാജ്യം", "ഏതാണ്?", "പാഠം", "ബ്രിട്ടീഷ് സാമ്രാജ്യം"),
    ("mr", "हे ब्रिटिश साम्राज्य होते आणि काळ", "काय होते?", "परिच्छेद", "ब्रिटिश साम्राज्य"),
    ("or", "ବ୍ରିଟିଶ ସାମ୍ରାଜ୍ୟ", "କଣ?", "ଅନୁଚ୍ଛେଦ", "ବ୍ରିଟିଶ ସାମ୍ରାଜ୍ୟ"),
    ("pa", "ਬ੍ਰਿਟਿਸ਼ ਸਾਮਰਾਜ", "ਕੀ ਸੀ?", "ਪੈਰਾ", "ਬ੍ਰਿਟਿਸ਼ ਸਾਮਰਾਜ"),
    ("ta", "பிரிட்டிஷ் பேரரசு", "எது?", "பத்தி", "பிரிட்டிஷ் பேரரசு"),
    ("te", "బ్రిటిష్ సామ్రాజ్యం", "ఏమిటి?", "పేరా", "బ్రిటిష్ సామ్రాజ్యం"),
]


class TestLanguageComplianceV3TenLang(unittest.TestCase):
    def test_all_10_languages_compliant_and_cross_script_detection(self) -> None:
        for lc, text, q, ev, gold in PURE_SAMPLES_10:
            with self.subTest(lang=lc):
                r = classify_language_compliance_10lang(text, lc, q, ev, gold)
                self.assertEqual(r["compliance_category"], "target_language_compliant")
                self.assertTrue(r["is_acceptable_preserving_code_mix"])
                self.assertTrue(r["is_pure_target_script_indic"])
                self.assertFalse(r["is_error"])

                # Legitimate source-grounded technical code-mixing MUST be acceptable and NOT an error
                r_cm = classify_language_compliance_10lang(
                    f"{text} Class II MHC",
                    lc,
                    q,
                    f"{ev} Class II MHC receptor",
                    gold,
                )
                self.assertEqual(r_cm["compliance_category"], "legitimate_code_mixed")
                self.assertEqual(r_cm["code_mix_status"], "legitimate_source_code_mix")
                self.assertTrue(r_cm["is_code_mixed"])
                self.assertTrue(r_cm["is_legitimate_code_mixed"])
                self.assertTrue(r_cm["is_acceptable_preserving_code_mix"])
                self.assertFalse(r_cm["is_error"])

                # Unprompted English word mixed with target Indic script reported separately
                r_ucm = classify_language_compliance_10lang(
                    f"{text} unpromptedword",
                    lc,
                    q,
                    ev,
                    gold,
                )
                self.assertEqual(r_ucm["compliance_category"], "unprompted_code_mixed")
                self.assertEqual(r_ucm["code_mix_status"], "unprompted_code_mix")
                self.assertTrue(r_ucm["is_code_mixed"])
                self.assertFalse(r_ucm["is_legitimate_code_mixed"])
                self.assertTrue(r_ucm["is_error"])

    def test_hindi_marathi_shared_devanagari_never_conflated_with_language(self) -> None:
        # Neutral Devanagari proper noun has NO hi/mr lexical markers -> MUST report uncertain!
        r_hi = classify_language_compliance_10lang("विलियम पिट", "hi", "कौन?", "विलियम पिट", "विलियम पिट")
        r_mr = classify_language_compliance_10lang("विलियम पिट", "mr", "कोण?", "विलियम पिट", "विलियम पिट")
        self.assertEqual(r_hi["compliance_category"], "uncertain_shared_script")
        self.assertEqual(r_mr["compliance_category"], "uncertain_shared_script")
        self.assertTrue(r_hi["is_language_uncertain"])
        self.assertTrue(r_mr["is_language_uncertain"])
        # Not marked as error because short Devanagari entity answers are valid
        self.assertTrue(r_hi["is_acceptable_preserving_code_mix"])
        self.assertFalse(r_mr["is_error"])

        # Hindi prose returned for Marathi prompt -> caught as shared-script opposite-language mismatch!
        r_wrong = classify_language_compliance_10lang(
            "यह उत्तर दस्तावेज़ में नहीं है।",
            "mr",
            "कोणते?",
            "परिच्छेद",
            "उत्तर",
        )
        self.assertEqual(r_wrong["compliance_category"], "uncertain_shared_script_cross_language")
        self.assertTrue(r_wrong["is_error"])

        # Genuine Marathi prose with 'ळ' / 'आहे' confirmed cleanly for mr
        r_mr_ok = classify_language_compliance_10lang(
            "सत्ता काळातील महत्त्वाचा भाग आहे.",
            "mr",
            "काय?",
            "परिच्छेद",
            "भाग",
        )
        self.assertEqual(r_mr_ok["compliance_category"], "target_language_compliant")
        self.assertFalse(r_mr_ok["is_language_uncertain"])
        self.assertFalse(r_mr_ok["is_error"])

    def test_numeric_and_source_technical_preserved_and_labeled_uncertain(self) -> None:
        r_num = classify_language_compliance_10lang("1996", "gu", "ક્યારે?", "1996 માં", "1996")
        self.assertEqual(r_num["compliance_category"], "numeric_or_allowed_source_only")
        self.assertTrue(r_num["is_language_uncertain"])
        self.assertTrue(r_num["is_acceptable_preserving_code_mix"])
        self.assertFalse(r_num["is_error"])

    def test_ufffd_extrinsic_script_and_empty_rejected(self) -> None:
        r_ufffd = classify_language_compliance_10lang("தமிழ் \ufffd", "ta", "எது?", "பத்தி", "தமிழ்")
        self.assertEqual(r_ufffd["compliance_category"], "non_target_script_or_ufffd")
        self.assertEqual(r_ufffd["compliance_subtype"], "ufffd")
        self.assertTrue(r_ufffd["is_error"])

        r_ext = classify_language_compliance_10lang("தமிழ் বাংলা", "ta", "எது?", "பத்தி", "தமிழ்")
        self.assertEqual(r_ext["compliance_category"], "non_target_script_or_ufffd")
        self.assertEqual(r_ext["compliance_subtype"], "extrinsic_script")
        self.assertTrue(r_ext["is_error"])

        r_emp = classify_language_compliance_10lang("", "or", "କଣ?", "ଅନୁଚ୍ଛେଦ", "ଉତ୍ତର")
        self.assertEqual(r_emp["compliance_category"], "empty_or_rejected")
        self.assertTrue(r_emp["is_error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
