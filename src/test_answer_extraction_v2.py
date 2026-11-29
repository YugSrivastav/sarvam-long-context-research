"""Synthetic unit tests verifying all Protocol v2 fixes and multilingual markers."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_extraction_v2 import extract_answer_v2  # noqa: E402


class TestAnswerExtractionV2(unittest.TestCase):
    def test_strips_leading_inst_and_recovers_exact_bengali_answer(self):
        raw = " [/INST]\n উইলিয়াম পিট </s>\n [end of text]\n"
        res = extract_answer_v2(raw, 18)
        self.assertEqual(res["extracted_answer"], "উইলিয়াম পিট")
        self.assertIn("stripped_leading_inst_marker", res["extraction_flags"])
        self.assertIn("truncated_at_structural_marker", res["extraction_flags"])
        self.assertFalse(res["is_malformed_or_ambiguous"])

    def test_leading_inst_only_still_empty_and_malformed(self):
        raw = " [/INST]\n </s>\n [end of text]\n"
        res = extract_answer_v2(raw, 10)
        self.assertEqual(res["extracted_answer"], "")
        self.assertIn("empty_extraction", res["extraction_flags"])
        self.assertTrue(res["is_malformed_or_ambiguous"])

    def test_strips_leading_answer_labels_multilingual(self):
        cases = [
            ("Answer (concise phrase from the documents): William Pitt\n\nQuestion: Next?", "William Pitt"),
            ("উত্তর: নিউ রশেল\n\nপ্রশ্ন: পরের?", "নিউ রশেল"),
            ("বাংলায় সংক্ষিপ্ত উত্তরঃ ব্রিটিশ\n\nনথিসমূহ:", "ব্রিটিশ"),
            ("हिन्दी में संक्षिप्त उत्तर: ब्रिटेन\n\nप्रश्न: अगला?", "ब्रिटेन"),
            ("தமிழில் சுருக்கமான பதில்: 10\n\nகேள்வி: அடுத்து?", "10"),
        ]
        for raw, expected in cases:
            res = extract_answer_v2(raw, 20)
            self.assertEqual(res["extracted_answer"], expected)
            self.assertIn("stripped_leading_answer_label", res["extraction_flags"])
            self.assertFalse(res["is_malformed_or_ambiguous"])

    def test_detects_unbracketed_synthetic_document_headers(self):
        for raw in [
            "\n\n Document dak-650667-s2-r1\n\n Document dak-6381-s0-r2",
            "\n\n Document dak-194057-s0-r0\n जुआ काली क्षेत्र के साथ जुड़ा हुआ है",
            "Documents: \n something",
            "নথি dak-1234-s0-r0\n বাংলা",
            "दस्तावेज़ dak-999-s1-r0\n हिन्दी",
            "ஆவணம் dak-555-s0-r0\n தமிழ்",
        ]:
            res = extract_answer_v2(raw, 64)
            self.assertEqual(res["extracted_answer"], "")
            self.assertIn("starts_with_structural_marker", res["extraction_flags"])
            self.assertTrue(res["is_malformed_or_ambiguous"])

    def test_does_not_false_positive_on_ordinary_noun_document(self):
        raw = "Document retention policy\n\nQuestion: What?"
        res = extract_answer_v2(raw, 15)
        self.assertEqual(res["extracted_answer"], "Document retention policy")
        self.assertFalse(res["is_malformed_or_ambiguous"])

    def test_preserves_answer_before_unbracketed_or_localized_markers(self):
        cases = [
            ("10 Document dak-100-s0-r0 text here", "10"),
            ("উইলিয়াম পিট\nপ্রশ্ন: কে?", "উইলিয়াম পিট"),
            ("উইলিয়াম পিট\nউত্তরঃ অন্য কিছু", "উইলিয়াম পিট"),
            ("विलियम पिट\nप्रश्न: किसने?", "विलियम पिट"),
            ("வில்லியம் பிட்\nகேள்வி: யார்?", "வில்லியம் பிட்"),
            ("வில்லியம் பிட்\nபதில்: வேறு", "வில்லியம் பிட்"),
        ]
        for raw, expected in cases:
            res = extract_answer_v2(raw, 30)
            self.assertEqual(res["extracted_answer"], expected)
            self.assertIn("truncated_at_structural_marker", res["extraction_flags"])
            self.assertFalse(res["is_malformed_or_ambiguous"])

    def test_long_unstopped_span_is_diagnostic_not_malformed(self):
        raw = (
            "வயதானவர்களில் நோயெதிர்ப்புத் தன்மை பலவீனத்திற்கு, "
            "வயதாகும்போது படிப்படியாக ஹார்மோன் நிலைகள் குறைவது ஒரு காரணமாகக் கருதப்படுகிறது.\n\n"
            "கேள்வி: மற்றொரு கேள்வி?"
        )
        res = extract_answer_v2(raw, 64)
        self.assertGreater(len(res["extracted_answer"]), 120)
        self.assertIn("long_unstopped_span", res["extraction_flags"])
        self.assertFalse(res["is_malformed_or_ambiguous"])

    def test_repetitive_loop_still_marked_malformed(self):
        raw = "alpha beta gamma, alpha beta gamma, alpha beta gamma, alpha beta gamma"
        res = extract_answer_v2(raw, 64)
        self.assertIn("repetitive_loop", res["extraction_flags"])
        self.assertTrue(res["is_malformed_or_ambiguous"])

    def test_early_end_of_text_collapse_remains_empty(self):
        raw = "\n [end of text]\n"
        res = extract_answer_v2(raw, 4)
        self.assertEqual(res["extracted_answer"], "")
        self.assertIn("empty_extraction", res["extraction_flags"])
        self.assertTrue(res["is_malformed_or_ambiguous"])

    def test_explanation_and_internal_newline_keep_first_line(self):
        raw_exp = " তিনি কোরান নিষিদ্ধ করতে চাননি।\n Explanation: [/INST]\n অন্য কিছু"
        res_exp = extract_answer_v2(raw_exp, 64)
        self.assertEqual(res_exp["extracted_answer"], "তিনি কোরান নিষিদ্ধ করতে চাননি।")
        self.assertIn("truncated_at_structural_marker", res_exp["extraction_flags"])
        self.assertFalse(res_exp["is_malformed_or_ambiguous"])

        raw_nl = " প্রথম উত্তর।\n দ্বিতীয় অতিরিক্ত লাইন।"
        res_nl = extract_answer_v2(raw_nl, 32)
        self.assertEqual(res_nl["extracted_answer"], "প্রথম উত্তর।")
        self.assertIn("had_internal_newline", res_nl["extraction_flags"])
        self.assertFalse(res_nl["is_malformed_or_ambiguous"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
