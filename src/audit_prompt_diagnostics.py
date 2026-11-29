"""Development-only Diagnostic and Prompt Quality Audit for Sarvam-1 Pilot-900.

Reads frozen canonical outputs (results/analysis/pilot_900/), prompt files
(data/generated/pilot_tracks/), and dev XQuAD-IN files (data/raw/xquad_in/)
without running inference, altering raw generations/scores, or touching test data.
Outputs structured diagnostic CSVs and JSON summaries under
results/analysis/prompt_diagnostic_audit/.
"""

import csv
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_extraction import STRUCTURAL_SPLIT_RE, STRUCTURAL_START_RE  # noqa: E402
from scoring_metrics import compute_em_f1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCORING_CSV = ROOT / "results" / "analysis" / "pilot_900" / "per_run_scoring.csv"
TRACK_A_JSONL = ROOT / "data" / "generated" / "pilot_tracks" / "track_a.jsonl"
TRACK_B_JSONL = ROOT / "data" / "generated" / "pilot_tracks" / "track_b.jsonl"
XQUAD_DEV_DIR = ROOT / "data" / "raw" / "xquad_in"
PILOT_DESIGN_CSV = ROOT / "metadata" / "pilot_10_questions_design.csv"
FROZEN_CFG_JSON = ROOT / "results" / "inference" / "frozen_inference_config_v2.json"
OUT_DIR = ROOT / "results" / "analysis" / "prompt_diagnostic_audit"

LLAMA_TOKENIZE_BIN = "/mnt/c/llama-cpp/llama-tokenize.exe"

LANGUAGES = ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
PILOT_LANGS = ["bn", "hi", "ta"]

# Prompt Variants for Task 4 (preserving [Document <id>], document texts, and {question} verbatim)
VARIANT_A_HEADER = (
    "Answer the question using only the provided documents. "
    "Give a concise answer directly from the documents. "
    'If the answer is not present in the documents, respond "Not found".\n\n'
    "Documents:\n"
)


def format_footer_a(question: str) -> str:
    return f"\n\nQuestion: {question}\nAnswer (concise phrase from the documents):"


VARIANTS_BC = {
    "bn": {
        "B_header": (
            "শুধুমাত্র প্রদত্ত নথিগুলোর ভিত্তিতে প্রশ্নের উত্তর দিন। "
            "নথিগুলো থেকে সরাসরি একটি সংক্ষিপ্ত উত্তর দিন। "
            'উত্তরটি নথিগুলোতে না থাকলে "পাওয়া যায়নি" লিখুন।\n\n'
            "নথিসমূহ:\n"
        ),
        "B_footer_fn": lambda q: f"\n\nপ্রশ্ন: {q}\nউত্তর (নথি থেকে সংক্ষিপ্ত বাক্যাংশ):",
        "C_header": (
            "শুধুমাত্র প্রদত্ত নথিগুলোর ভিত্তিতে প্রশ্নের উত্তর দিন। "
            "প্রশ্নটি যে ভাষায় করা হয়েছে সেই ভাষায় (বাংলায়) নথিগুলো থেকে সরাসরি একটি সংক্ষিপ্ত উত্তর দিন। "
            'উত্তরটি নথিগুলোতে না থাকলে "পাওয়া যায়নি" লিখুন।\n\n'
            "নথিসমূহ:\n"
        ),
        "C_footer_fn": lambda q: f"\n\nপ্রশ্ন: {q}\nবাংলায় সংক্ষিপ্ত উত্তর:",
    },
    "hi": {
        "B_header": (
            "केवल दिए गए दस्तावेज़ों के आधार पर प्रश्न का उत्तर दें। "
            "दस्तावेज़ों से सीधे एक संक्षिप्त उत्तर दें। "
            'यदि उत्तर दस्तावेज़ों में मौजूद नहीं है, तो "नहीं मिला" लिखें।\n\n'
            "दस्तावेज़:\n"
        ),
        "B_footer_fn": lambda q: f"\n\nप्रश्न: {q}\nउत्तर (दस्तावेज़ों से संक्षिप्त वाक्यांश):",
        "C_header": (
            "केवल दिए गए दस्तावेज़ों के आधार पर प्रश्न का उत्तर दें। "
            "जिस भाषा में प्रश्न पूछा गया है, उसी भाषा (हिन्दी) में दस्तावेज़ों से सीधे एक संक्षिप्त उत्तर दें। "
            'यदि उत्तर दस्तावेज़ों में मौजूद नहीं है, तो "नहीं मिला" लिखें।\n\n'
            "दस्तावेज़:\n"
        ),
        "C_footer_fn": lambda q: f"\n\nप्रश्न: {q}\nहिन्दी में संक्षिप्त उत्तर:",
    },
    "ta": {
        "B_header": (
            "வழங்கப்பட்டுள்ள ஆவணங்களின் அடிப்படையில் மட்டுமே கேள்விக்குப் பதிலளிக்கவும். "
            "ஆவணங்களிலிருந்து நேரடியாக ஒரு சுருக்கமான பதிலைத் தரவும். "
            'பதில் ஆவணங்களில் இல்லையெனில் "கிடைக்கவில்லை" எனப் பதிலளிக்கவும்.\n\n'
            "ஆவணங்கள்:\n"
        ),
        "B_footer_fn": lambda q: f"\n\nகேள்வி: {q}\nபதில் (ஆவணங்களிலிருந்து சுருக்கமான சொற்றொடர்):",
        "C_header": (
            "வழங்கப்பட்டுள்ள ஆவணங்களின் அடிப்படையில் மட்டுமே கேள்விக்குப் பதிலளிக்கவும். "
            "கேள்வி கேட்கப்பட்டுள்ள அதே மொழியில் (தமிழில்) ஆவணங்களிலிருந்து நேரடியாக ஒரு சுருக்கமான பதிலைத் தரவும். "
            'பதில் ஆவணங்களில் இல்லையெனில் "கிடைக்கவில்லை" எனப் பதிலளிக்கவும்.\n\n'
            "ஆவணங்கள்:\n"
        ),
        "C_footer_fn": lambda q: f"\n\nகேள்வி: {q}\nதமிழில் சுருக்கமான பதில்:",
    },
}


# Task 1 manual classification mapping across all 161 unique (lang, qid, extracted_answer) items in the 259 subset
# Categories strictly match Task 1 spec:
# 1. "Plausible English translation of the expected answer"
# 2. "Relevant but incomplete English answer"
# 3. "Unrelated English continuation"
# 4. "Structural continuation"
# 5. "Nonsensical or malformed output"
EXACT_CAT_MAP = {
    # 5733d249d058e614000b6331 -> William Pitt
    ("5733d249d058e614000b6331", "William Pitt"): "Plausible English translation of the expected answer",
    ("5733d249d058e614000b6331", "William Pitt."): "Plausible English translation of the expected answer",
    ("5733d249d058e614000b6331", "William Pitt (1708-1778)"): "Plausible English translation of the expected answer",
    ("5733d249d058e614000b6331", "William Pitt the Elder"): "Plausible English translation of the expected answer",
    ("5733d249d058e614000b6331", "William Pitt the Younger"): "Relevant but incomplete English answer",
    ("5733d249d058e614000b6331", "William Pitt the Younger."): "Relevant but incomplete English answer",
    ("5733d249d058e614000b6331", "William B. Pitt"): "Relevant but incomplete English answer",
    ("5733d249d058e614000b6331", "William Henry Fort."): "Nonsensical or malformed output",
    ("5733d249d058e614000b6331", "William, the king of the colonies."): "Nonsensical or malformed output",
    ("5733d249d058e614000b6331", "Neighbourhood Benjamin"): "Nonsensical or malformed output",
    # 57108c95b654c5140001f979 -> New Rochelle
    ("57108c95b654c5140001f979", "New Rochelle"): "Plausible English translation of the expected answer",
    ("57108c95b654c5140001f979", "New Rochelle, New York"): "Plausible English translation of the expected answer",
    ("57108c95b654c5140001f979", "New York"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New York."): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New York City"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New York City."): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New York City, New York"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New York, USA."): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Paltz"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Paltz, New York"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Paltz, New York."): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Rush"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Rush, New York"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Rush, New York."): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Ross, New York"): "Relevant but incomplete English answer",
    ("57108c95b654c5140001f979", "New Rushal"): "Nonsensical or malformed output",
    ("57108c95b654c5140001f979", "New Rushleigh"): "Nonsensical or malformed output",
    ("57108c95b654c5140001f979", "New Risal, New York."): "Nonsensical or malformed output",
    ("57108c95b654c5140001f979", "New Rolles, New York."): "Nonsensical or malformed output",
    ("57108c95b654c5140001f979", "New Rselia"): "Nonsensical or malformed output",
    ("57108c95b654c5140001f979", "New Rselle"): "Nonsensical or malformed output",
    ("57108c95b654c5140001f979", "New Palatka, New York."): "Nonsensical or malformed output",
    # 5730b6592461fd1900a9cfcf -> British / Britain / British Empire
    ("5730b6592461fd1900a9cfcf", "British Empire"): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "British Empire."): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "Britain"): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "Britain."): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "Great Britain"): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "United Kingdom"): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "United Kingdom."): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "United Kingdom (UK)"): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "United Kingdom of Great Britain and Ireland"): "Plausible English translation of the expected answer",
    ("5730b6592461fd1900a9cfcf", "Document dak-650667-s2-r1"): "Structural continuation",
    # 5729f1fcaf94a219006aa6d5 -> Class I MHC molecules
    ("5729f1fcaf94a219006aa6d5", "MHC molecules"): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "MHC molecules."): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "MHC-1 மற்றும் MHC-2."): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "B-cells"): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "B-cells."): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "B cells"): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "B cells."): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "γδ T cells"): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "γδ T कोशिकाएं"): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "antigen-presenting cells (APCs)"): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "B और T कोशिकाओं के बीच का अंतर."): "Relevant but incomplete English answer",
    ("5729f1fcaf94a219006aa6d5", "T cells, যা টিউস বা 'টিউস' হিসাবে পরিচিত, একটি রোগের সাথে সম্পর্কিত।"): "Nonsensical or malformed output",
    ("5729f1fcaf94a219006aa6d5", "Not found."): "Structural continuation",
    # 56e7578a37bdd419002c3eab -> normal parental discipline
    ("56e7578a37bdd419002c3eab", "physical punishment"): "Relevant but incomplete English answer",
    ("56e7578a37bdd419002c3eab", "punishments"): "Relevant but incomplete English answer",
    ("56e7578a37bdd419002c3eab", "school discipline."): "Relevant but incomplete English answer",
    ("56e7578a37bdd419002c3eab", "The teachers were expected to be well-behaved."): "Relevant but incomplete English answer",
    # 56f89a959b226e1400dd0ca1 -> published for thorough examination
    ("56f89a959b226e1400dd0ca1", "Quran"): "Relevant but incomplete English answer",
    ("56f89a959b226e1400dd0ca1", "Muhammadism was empty minded."): "Relevant but incomplete English answer",
    ("56f89a959b226e1400dd0ca1", "Muhammad-Takhsi-Khuti, Shaksti-Kuli, Pilpot-Khana, Pilpot-Kurp, Pilpot-Kushti, Pilpot-Kushti, Pilpot-Kh"): "Nonsensical or malformed output",
    # 5729fb003f37b31900478627 -> decreasing hormone levels
    ("5729fb003f37b31900478627", "Hormones."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "VITAMIN D"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "VITAMIN D."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "ভাইটামিন D"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "ভাইটামিন D."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "ভাইটামিন D குறைபாடு"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "ভাইটামিন D குறைபாடு."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "வைட்டமின் D குறைபாடு"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "வைட்டமின் D குறைபாடு."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "விட்டமின் D குறைபாடு."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "UVB বিচ্ছুরণের মাধ্যমে তৈরি হওয়া কোলেক্যালসিফেরল উৎপাদন কম হওয়া।"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "age"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "Age."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "aging"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "ageing"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "Ageing."): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "age-related diseases"): "Relevant but incomplete English answer",
    ("5729fb003f37b31900478627", "Positively influenced by the JPY 1982, Bubba."): "Nonsensical or malformed output",
    # 57291beb1d04691400779056 -> small-scale manufacturing
    ("57291beb1d04691400779056", "Industrial"): "Relevant but incomplete English answer",
    ("57291beb1d04691400779056", "Industrial development"): "Relevant but incomplete English answer",
    ("57291beb1d04691400779056", "Industrialization"): "Relevant but incomplete English answer",
    ("57291beb1d04691400779056", "Industrialized country"): "Relevant but incomplete English answer",
    ("57291beb1d04691400779056", "Methods of production."): "Relevant but incomplete English answer",
    ("57291beb1d04691400779056", "Document dak-194057-s0-r0"): "Structural continuation",
    ("57291beb1d04691400779056", "Crowns, peirces, 1963, 1965, 1977, 1982, 1986, 1992, 1993, 1994, 1995, 1"): "Nonsensical or malformed output",
    # 56bec2013aeaaa14008c9375 -> 10 (Windows 10)
    ("56bec2013aeaaa14008c9375", "CBS"): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "CBS."): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "CBS TV"): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "CBS Sports apk"): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "CBS Sports app was available on Windows 7."): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "CBS ने Windows के लिए एक स्पोर्ट्स ऐप्लिकेशन जारी किया."): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "CBS ने एक नए स्पोर्ट्स ऐप्लिकेशन पर काम किया।"): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "Windows 2000"): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "Verizon Communications"): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "X-box ஒன்"): "Relevant but incomplete English answer",
    ("56bec2013aeaaa14008c9375", "CBS sports ஆப்ஸை Windowsஸின் எந்தப் பதிப்பு ஆதரிக்கிறது?"): "Structural continuation",
    # 56d9c5e7dc89441400fdb7dc -> falling behind / trailing
    ("56d9c5e7dc89441400fdb7dc", "Denver's 3–0 lead over Carolina in the first quarter"): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Denver's 3–0 lead over the Panthers"): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Denver 3–0 এ এগিয়ে থেকে শুরু করে।"): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Denver Broncos के खिलाफ़"): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Denver ने खेल की शुरुआत में एक मजबूत शुरुआत की."): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Denver team."): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Panthers"): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Panthers ने पहले ही अपने पहले दो गेम हार चुके थे।"): "Relevant but incomplete English answer",
    ("56d9c5e7dc89441400fdb7dc", "Crowning of the athlete who will not win."): "Nonsensical or malformed output",
}


def norm_nfc(t: str) -> str:
    return unicodedata.normalize("NFC", " ".join(str(t).split()))


def is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "M", "N")


def boundary_contains(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    h_cf, n_cf = haystack.casefold(), needle.casefold()
    for m in re.finditer(re.escape(n_cf), h_cf):
        s, e = m.span()
        if (s == 0 or not is_word_char(h_cf[s - 1])) and (e == len(h_cf) or not is_word_char(h_cf[e])):
            return True
    return False


def script_profile(text: str, lang_code: str) -> str:
    """Distinguish pure ASCII Latin vs mixed target-Indic + ASCII vs non-target."""
    ranges = {
        "bn": (0x0980, 0x09FF),
        "hi": (0x0900, 0x097F),
        "ta": (0x0B80, 0x0BFF),
    }
    lo, hi = ranges[lang_code]
    has_target = any(lo <= ord(c) <= hi for c in text)
    has_ascii = any("A" <= c <= "Z" or "a" <= c <= "z" for c in text)
    if has_ascii and not has_target:
        return "pure_ascii_latin"
    if has_ascii and has_target:
        return "mixed_indic_and_ascii"
    return "other"


def classify_259_row(row: dict) -> str:
    qid = row["question_id"]
    ext = row["extracted_answer"]
    if (qid, ext) in EXACT_CAT_MAP:
        return EXACT_CAT_MAP[(qid, ext)]
    # Check remaining explicit unrelated items
    unrelated_known = {
        "A US concept.", "A. A runner.", "New Zealand", "The Caribbean", "James",
        "Panthers vs. Bears", "The 1989–90 Carolina Panthers.", "punishments were often harsh and sometimes deadly.",
        "judicial reexamination", "Denver kick-offs and Peton Manning passes.", "sex, attention, or shock",
        "2036 A.D.", "Bombay, Bombay Hijra, Bombay Hijra.", "Jalalabad", "Montreal.", "Cairo, Egypt.",
        "Casino", "Cigarette industry", "Substitute for a steel-tapping process.", "gambling",
        "Water management.", "The 10th decade of the 19th century.", "Alcoholic drinks in the Vichy area.",
        "technological advancements.", "Jharkhand", "France", "United States", "United States.", "United States of America",
        "India.", "Kings of Kings, Emperor of the World.", "Canada", "Japan",
        "Lord Bennett", "Lord Carnarvon", "Lord Rosebare and Lord Chamberlain", "Lord Rosebay",
        "Nawab of Rohilkhand", "Sir Frank Benison.", "Lord Kitchener", "Colonialism.", "The Royal Navy.",
        "General Charles Gordon", "General Charles Gordon.", "Nelson Mandela.",
        "2016 সালে, CBS-এর সাথে তার কিছু নথি-পত্রের সম্পর্ক ছিল।",
    }
    if ext in unrelated_known:
        return "Unrelated English continuation"
    raise ValueError(f"Unmapped 259 item: {qid=} {ext=}")


def llama_tokenize_count(gguf_win: str, text: str) -> int:
    proc = subprocess.run(
        [LLAMA_TOKENIZE_BIN, "-m", gguf_win, "--stdin", "--ids", "--log-disable"],
        input=text.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    ids = json.loads(out_lines[-1])
    return len(ids)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(SCORING_CSV.open(encoding="utf-8")))
    assert len(rows) == 900

    # Load XQuAD dev across all 10 languages
    all_dev = {
        c: {str(x["id"]): x for x in json.loads((XQUAD_DEV_DIR / f"xquad_{c}_dev.json").read_text(encoding="utf-8"))["examples"]}
        for c in LANGUAGES
    }
    pilot_qids = sorted({r["question_id"] for r in rows})
    ev_lookup = {}
    for lc in PILOT_LANGS:
        for qid in pilot_qids:
            ex = all_dev[lc][qid]
            ev_lookup[(lc, qid)] = {
                "question": ex["question"],
                "answer": ex["answers"][0]["text"],
                "context": norm_nfc(ex["context"]),
            }

    # ---------------- TASK 1: Categorize the 259 non-malformed zero-F1 ASCII Latin completions ----------------
    ascii_259 = [
        r for r in rows
        if r["is_malformed_or_ambiguous"] == "False"
        and r["has_ascii_latin_ext"] == "True"
        and float(r["token_f1"]) == 0.0
    ]
    assert len(ascii_259) == 259

    all_259_records = []
    for r in ascii_259:
        cat = classify_259_row(r)
        prof = script_profile(r["extracted_answer"], r["language_code"])
        ev = ev_lookup[(r["language_code"], r["question_id"])]
        all_259_records.append({
            "experiment_id": r["experiment_id"],
            "condition": r["condition"],
            "rope_config": r["rope_config"],
            "rope_regime": r["rope_regime"],
            "language_code": r["language_code"],
            "seq_len": r["seq_len"],
            "req_pos": r["req_pos"],
            "question_id": r["question_id"],
            "evidence_passage_id": r["evidence_passage_id"],
            "is_evidence_exact_substring": r["is_evidence_exact_substring"],
            "diagnostic_category": cat,
            "script_profile": prof,
            "gold_answer": r["gold_answer"],
            "extracted_answer": r["extracted_answer"],
            "raw_model_answer": r["raw_model_answer"],
            "token_f1": r["token_f1"],
            "evidence_excerpt": ev["context"][:300],
        })

    # Write full 259 table
    f_all259 = OUT_DIR / "english_output_all_259_classified.csv"
    with f_all259.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_259_records[0].keys()))
        w.writeheader()
        w.writerows(all_259_records)

    # Write Task 1 summary table (overall, by_language, by_seq_len, by_condition, by_rope_config, by_script_profile)
    cats_ordered = [
        "Plausible English translation of the expected answer",
        "Relevant but incomplete English answer",
        "Unrelated English continuation",
        "Structural continuation",
        "Nonsensical or malformed output",
    ]
    summary_rows = []

    def add_group_summary(group_type: str, group_val: str, subset: list[dict]) -> None:
        cnt = Counter(x["diagnostic_category"] for x in subset)
        scnt = Counter(x["script_profile"] for x in subset)
        row_out = {
            "group_type": group_type,
            "group_value": group_val,
            "n_total": len(subset),
            "pure_ascii_latin": scnt["pure_ascii_latin"],
            "mixed_indic_and_ascii": scnt["mixed_indic_and_ascii"],
        }
        for c in cats_ordered:
            row_out[c] = cnt[c]
        summary_rows.append(row_out)

    add_group_summary("overall", "ALL_259", all_259_records)
    for lc in PILOT_LANGS:
        add_group_summary("language", lc, [x for x in all_259_records if x["language_code"] == lc])
    for sl in ["4096", "8192", "12288", "16384"]:
        add_group_summary("seq_len", sl, [x for x in all_259_records if x["seq_len"] == sl])
    for cond in ["track_a_native", "track_b_native", "track_b_native_extrapolation", "track_b_scaled"]:
        add_group_summary("condition", cond, [x for x in all_259_records if x["condition"] == cond])
    for rc in ["native", "yarn_scale2"]:
        add_group_summary("rope_config", rc, [x for x in all_259_records if x["rope_config"] == rc])

    with (OUT_DIR / "english_output_classification_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Create stratified manual-review CSV (~50 diverse rows spanning all categories, languages, conditions, seq_lens)
    manual_sample = []
    by_cat = defaultdict(list)
    for rec in sorted(
        all_259_records,
        key=lambda x: (x["diagnostic_category"], x["language_code"], x["condition"], int(x["seq_len"]), x["question_id"], x["experiment_id"]),
    ):
        by_cat[rec["diagnostic_category"]].append(rec)

    for cat in cats_ordered:
        pool = by_cat[cat]
        by_lang_buckets = {lc: [r for r in pool if r["language_code"] == lc] for lc in PILOT_LANGS}
        seen_sig = set()
        picked = 0
        idx_map = {lc: 0 for lc in PILOT_LANGS}
        progressed = True
        while picked < 12 and progressed:
            progressed = False
            for lc in PILOT_LANGS:
                bucket = by_lang_buckets[lc]
                while idx_map[lc] < len(bucket):
                    rec = bucket[idx_map[lc]]
                    idx_map[lc] += 1
                    sig = (rec["language_code"], rec["question_id"], rec["extracted_answer"])
                    if sig not in seen_sig:
                        seen_sig.add(sig)
                        manual_sample.append(rec)
                        picked += 1
                        progressed = True
                        break
                if picked >= 12:
                    break

    with (OUT_DIR / "english_output_manual_review.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manual_sample[0].keys()))
        w.writeheader()
        w.writerows(manual_sample)

    # ---------------- TASK 2: Answer Extraction Audit ----------------
    empties = [r for r in rows if r["empty_extraction"] == "True"]
    empty_audit_rows = []
    empty_subtype_counts = Counter()
    for r in empties:
        raw = r["raw_model_answer"]
        stripped = raw.replace("\r\n", "\n").lstrip(" \t\r\n")
        if re.match(r"^\[/?INST\]", stripped, flags=re.IGNORECASE):
            after_inst = re.sub(r"^\[/?INST\]\s*", "", stripped, flags=re.IGNORECASE)
            # Extract first chunk before </s> or [end of text] or \n\n
            after_inst_clean = re.split(r"(?:\n\s*\n|</s>|\[end of text\])", after_inst, flags=re.IGNORECASE)[0].strip()
            res_after = compute_em_f1(after_inst_clean, r["gold_answer"])
            subtype = "starts_with_inst_tag_hiding_content"
            recovered_span = after_inst_clean
            recovered_em = res_after["em"]
            recovered_f1 = res_after["token_f1"]
        elif stripped.lower().startswith("[end of text]") or stripped.lower().startswith("</s>"):
            subtype = "early_collapse_end_of_text"
            recovered_span = ""
            recovered_em = 0.0
            recovered_f1 = 0.0
        elif re.match(r"^(?:\[Document\b|Question\s*:)", stripped, flags=re.IGNORECASE):
            subtype = "skipped_directly_to_next_doc_or_question"
            recovered_span = ""
            recovered_em = 0.0
            recovered_f1 = 0.0
        else:
            subtype = "other_structural_start"
            recovered_span = ""
            recovered_em = 0.0
            recovered_f1 = 0.0
        empty_subtype_counts[subtype] += 1
        empty_audit_rows.append({
            "experiment_id": r["experiment_id"],
            "condition": r["condition"],
            "language_code": r["language_code"],
            "seq_len": r["seq_len"],
            "question_id": r["question_id"],
            "empty_subtype": subtype,
            "extraction_flags": r["extraction_flags"],
            "gold_answer": r["gold_answer"],
            "raw_model_answer": r["raw_model_answer"],
            "recovered_span_if_inst_stripped": recovered_span,
            "recovered_em": recovered_em,
            "recovered_f1": recovered_f1,
        })

    with (OUT_DIR / "empty_extractions_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(empty_audit_rows[0].keys()))
        w.writeheader()
        w.writerows(empty_audit_rows)

    # Other flagged extractions audit
    # 1) unbracketed Document leaks
    unbracketed_doc = [r for r in rows if re.match(r"^Document\s+", r["extracted_answer"])]
    # 2) had_leading_newline
    lead_nl = [r for r in rows if r["had_leading_newline"] == "True"]
    # 3) had_internal_newline
    int_nl = [r for r in rows if "had_internal_newline" in r["extraction_flags"]]
    # 4) long_unstopped_span non-loop
    long_nonloop = [r for r in rows if r["long_unstopped_span"] == "True" and r["repetitive_loop"] == "False"]
    # Check coherent single sentences in long_nonloop <= 8K
    long_nonloop_le8k = [r for r in long_nonloop if int(r["seq_len"]) <= 8192]
    long_nonloop_le8k_f1pos = [r for r in long_nonloop_le8k if float(r["token_f1"]) > 0.0]
    # Check gold answer word/char lengths in the 10 pilot questions + all 110 dev questions
    all_bn_hi_ta_gold_lens = [
        (lc, qid, len(all_dev[lc][qid]["answers"][0]["text"].split()), len(all_dev[lc][qid]["answers"][0]["text"]))
        for lc in PILOT_LANGS
        for qid in all_dev[lc]
    ]
    gold_gt12w = [x for x in all_bn_hi_ta_gold_lens if x[2] > 12]
    gold_gt120c = [x for x in all_bn_hi_ta_gold_lens if x[3] > 120]

    # Sample of flagged outputs for CSV
    flagged_sample = []
    for label, subset, k in [
        ("unbracketed_document_leak", unbracketed_doc, 5),
        ("long_nonloop_le8k_f1pos", sorted(long_nonloop_le8k_f1pos, key=lambda x: -float(x["token_f1"])), 12),
        ("had_internal_newline", int_nl, 10),
        ("had_leading_newline_nonempty", [r for r in lead_nl if r["empty_extraction"] == "False"], 10),
        ("repetitive_loop_sample", [r for r in rows if r["repetitive_loop"] == "True"][:10], 8),
    ]:
        for r in subset[:k]:
            flagged_sample.append({
                "audit_bucket": label,
                "experiment_id": r["experiment_id"],
                "condition": r["condition"],
                "language_code": r["language_code"],
                "seq_len": r["seq_len"],
                "extraction_flags": r["extraction_flags"],
                "is_malformed_or_ambiguous": r["is_malformed_or_ambiguous"],
                "pred_word_len": len(r["extracted_answer"].split()),
                "pred_char_len": len(r["extracted_answer"]),
                "token_f1": r["token_f1"],
                "gold_answer": r["gold_answer"],
                "extracted_answer": r["extracted_answer"],
                "raw_model_answer": r["raw_model_answer"],
            })

    with (OUT_DIR / "flagged_extractions_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flagged_sample[0].keys()))
        w.writeheader()
        w.writerows(flagged_sample)

    # ---------------- TASK 3: Translated-answer mismatch (15 pairs / 450 runs) ----------------
    # Verified causes across all 15 non-substring (lang, qid) pairs
    MISMATCH_META = {
        ("bn", "56d9c5e7dc89441400fdb7dc"): (
            "Yes",
            "morphology_inflection_and_tense_split",
            "Passage: 'এই প্রথম ক্য়ারোলিনা পিছিয়ে থাকতে শুরু করেছিল।' vs Gold: 'পিছিয়ে থাকার' (gerund/verbal-noun inflection 'থাকার' vs finite-infinitive 'থাকতে').",
        ),
        ("bn", "56e7578a37bdd419002c3eab"): (
            "Yes",
            "translation_paraphrase_and_morpheme_split",
            "Passage: 'সব ধরনের শৃঙ্খলা পরায়ণতা সহ, মা-বাবার পরিপূরক হিসেবে' vs Gold: 'মা-বাবার মতো সাধারণ শৃঙ্খলা পরায়ণতা' (word order + 'পরিপূরক' paraphrase vs 'মতো সাধারণ', plus 'পরায়ণতা' য়-nukta normalization vs 'পরায়ণতা').",
        ),
        ("bn", "56f89a959b226e1400dd0ca1"): (
            "Yes",
            "clause_boundary_and_pronoun_drop",
            "Passage: 'অনুপুঙ্খ বিচারবিবেচনা করার জন্য এটি প্রকাশ করতে চাইছিলেন।' vs Gold: 'অনুপুঙ্খ বিচারবিবেচনা করার জন্য প্রকাশ করা।' (gold drops object pronoun 'এটি' and changes infinitive+finite 'করতে চাইছিলেন' to verbal noun 'করা।' + trailing punctuation).",
        ),
        ("bn", "57291beb1d04691400779056"): (
            "Yes",
            "compound_and_hyphenation_mismatch",
            "Passage: 'যেখানে ক্ষুদ্রশিল্প হিসেবে ... উৎপন্ন হয়' vs Gold: 'ক্ষুদ্র-শিল্পোৎপাদন' (passage splits 'ক্ষুদ্রশিল্প হিসেবে' + 'উৎপন্ন', gold combines into hyphenated nominal compound).",
        ),
        ("bn", "5729fb003f37b31900478627"): (
            "Yes",
            "word_order_and_inflection_mismatch",
            "Passage: 'বয়সের সাথে হরমোনের মাত্রা ক্রমাগত কমতে থাকাই ... দায়ী' vs Gold: 'হরমোনের মাত্রা কমে যাওয়া' (passage inserts adverb 'ক্রমাগত' and uses 'কমতে থাকাই', gold uses concise 'কমে যাওয়া').",
        ),
        ("hi", "56d9c5e7dc89441400fdb7dc"): (
            "Yes",
            "morphology_postposition_vs_infinitive",
            "Passage: 'Carolina Panthers निचले पायदान पर मौजूद थी.' vs Gold: 'निचले पायदान पर आने का' (passage uses stative 'मौजूद थी', gold nominalizes English 'falling behind' as 'आने का').",
        ),
        ("hi", "56e7578a37bdd419002c3eab"): (
            "Yes",
            "translation_paraphrase_across_clauses",
            "Passage: 'माता-पिता की तरह व्यवहार करे. इसलिए, शिक्षक वे सभी तरीके आज़मा सकते थे जिन्हें माता-पिता अपने बच्चे को अनुशासन में रखने के लिए ज़रूरी समझते थे.' vs Gold: 'माता-पिता के अनुशासन में दिए जाने वाले सामान्य दंड' (gold summarizes clause with phrase 'सामान्य दंड' not verbatim in passage).",
        ),
        ("hi", "56f89a959b226e1400dd0ca1"): (
            "Yes",
            "morphology_passive_to_optative_noun_phrase",
            "Passage: 'वे चाहते थे कि इसकी जांच-परख की जानी चाहिए.' vs Gold: 'जांच-परख का अवसर मिले.' (same key compound 'जांच-परख', differing verbal frame 'की जानी चाहिए' vs 'का अवसर मिले.').",
        ),
        ("hi", "57291beb1d04691400779056"): (
            "Yes",
            "morphology_case_postposition_and_modifier_split",
            "Passage: 'एक छोटे स्तर का मैन्युफ़ैक्चरिंग उद्योग है' vs Gold: 'छोटे स्तर के मैन्युफ़ैक्चरिंग उद्योग से' (nominative 'का' vs oblique 'के ... से' driven by question phrasing 'किस काम से जुड़ा है').",
        ),
        ("hi", "5729f1fcaf94a219006aa6d5"): (
            "Yes",
            "morphology_genitive_postposition",
            "Passage: 'जानलेवा T कोशिकाएं सिर्फ़ क्लास I वाले एमएचसी अणुओं से जुड़े एंटीजन की पहचान करती हैं.' vs Gold: 'क्लास I वाले एमएचसी अणुओं की' (passage uses instrumental 'से', gold attaches genitive 'की' matching question grammar).",
        ),
        ("hi", "5729fb003f37b31900478627"): (
            "Yes",
            "modifier_insertion_and_postposition",
            "Passage: 'हॉर्मोन के स्तर में लगातार कमी आना है' vs Gold: 'हॉर्मोन के स्तर में कमी' (passage inserts 'लगातार' between 'में' and 'कमी', breaking contiguous substring match).",
        ),
        ("ta", "56e7578a37bdd419002c3eab"): (
            "Yes",
            "morphology_accusative_agglutinative_suffix",
            "Passage: 'பெற்றோரின் இயல்பான ஒழுங்கு நடவடிக்கைகளை மேற்கொண்டு' vs Gold: 'பெற்றோரின் இயல்பான ஒழுங்கு நடவடிக்கைகள்' (agglutinative plural+accusative '-களை' vs nominative '-கள்').",
        ),
        ("ta", "56f89a959b226e1400dd0ca1"): (
            "Yes",
            "clause_boundary_and_complementizer",
            "Passage: 'அது வெளியிடப்பட்டு கவனமாக ஆய்வுசெய்யப்பட வேண்டும் என்று அவர் விரும்பினார்.' vs Gold: 'கவனமாக ஆய்வுசெய்யப்பட வேண்டும் என்பதற்காக.' (gold replaces finite 'என்று அவர் விரும்பினார்' with purposive 'என்பதற்காக.').",
        ),
        ("ta", "57291beb1d04691400779056"): (
            "Yes",
            "word_separation_and_paraphrase",
            "Passage: 'சிறிய அளவில் உற்பத்தி செய்கிறது' vs Gold: 'சிறிய அளவிலான உற்பத்தி' (adverbial 'அளவில்' vs adjectival compound 'அளவிலான').",
        ),
        ("ta", "5729f1fcaf94a219006aa6d5"): (
            "Yes",
            "morphology_comitative_agglutinative_suffix",
            "Passage: 'கிளாஸ் I MHC மூலக்கூறுகளுடன் இணைக்கப்பட்ட ஆன்டிஜென்களை மட்டுமே' vs Gold: 'கிளாஸ் I MHC மூலக்கூறுகள்' (agglutinative plural+comitative '-களுடன்' vs nominative '-கள்').",
        ),
    }

    mismatch_rows = []
    for (lc, qid), (supported, cause, note) in sorted(MISMATCH_META.items()):
        sub_runs = [r for r in rows if r["language_code"] == lc and r["question_id"] == qid]
        ev = ev_lookup[(lc, qid)]
        f1_vals = [float(r["token_f1"]) for r in sub_runs]
        max_f1 = max(f1_vals)
        best_ext = max(sub_runs, key=lambda r: float(r["token_f1"]))["extracted_answer"]
        mismatch_rows.append({
            "language_code": lc,
            "question_id": qid,
            "evidence_passage_id": sub_runs[0]["evidence_passage_id"],
            "n_runs": len(sub_runs),
            "semantically_supported_by_passage": supported,
            "mismatch_cause": cause,
            "question": ev["question"],
            "gold_answer": ev["answer"],
            "mean_token_f1": round(sum(f1_vals) / len(f1_vals), 6),
            "max_token_f1": round(max_f1, 6),
            "highest_f1_extracted": best_ext,
            "evidence_alignment_note": note,
        })

    with (OUT_DIR / "translated_mismatch_15_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mismatch_rows[0].keys()))
        w.writeheader()
        w.writerows(mismatch_rows)

    # ---------------- TASK 4: Prompt-Language Alternatives & Exact GGUF Token Budgets ----------------
    cfg = json.loads(FROZEN_CFG_JSON.read_text(encoding="utf-8"))
    gguf_win = cfg["model"]["windows_path"]

    # Measure exact wrapper token counts (header & footer) using llama-tokenize.exe on sample prompts!
    # Also load all 540 prompts across track_a + track_b and compute exact token shifts using llama-tokenize on representative
    # full prompts AND exact differential measurement! Wait: can we verify full-prompt llama-tokenize on 18 prompts (3 langs x 3 variants x 2 seq_len)
    # AND fast differential across all 540? Wait: let's test if proxy_encode matches llama-tokenize 100% across A, B, C full prompts first!
    prompts_all = []
    for path in (TRACK_A_JSONL, TRACK_B_JSONL):
        with path.open(encoding="utf-8") as f:
            for line in f:
                prompts_all.append(json.loads(line))
    assert len(prompts_all) == 540

    # Build transformed prompt text for A, B, C cleanly
    def convert_prompt(prompt_text: str, lang_code: str, question: str, variant: str) -> str:
        assert prompt_text.startswith(VARIANT_A_HEADER), "Unexpected prompt header"
        expected_footer = format_footer_a(question)
        assert prompt_text.endswith(expected_footer), "Unexpected prompt footer"
        middle_docs = prompt_text[len(VARIANT_A_HEADER) : len(prompt_text) - len(expected_footer)]
        if variant == "A":
            return prompt_text
        spec = VARIANTS_BC[lang_code]
        if variant == "B":
            return spec["B_header"] + middle_docs + spec["B_footer_fn"](question)
        if variant == "C":
            return spec["C_header"] + middle_docs + spec["C_footer_fn"](question)
        raise ValueError(variant)

    # Run llama-tokenize.exe directly on representative prompts (1 per lang x track, plus header/footer per lang x variant)
    wrapper_budget_rows = []
    for lc in PILOT_LANGS:
        # Use a sample question for that lang
        sample_p = next(p for p in prompts_all if p["language_code"] == lc and p["configured_context_allocation"] == 4096)
        q = sample_p["question"]
        p_a = convert_prompt(sample_p["prompt"], lc, q, "A")
        p_b = convert_prompt(sample_p["prompt"], lc, q, "B")
        p_c = convert_prompt(sample_p["prompt"], lc, q, "C")

        # Measure header+footer isolated and full prompt via llama-tokenize.exe
        h_a_tok = llama_tokenize_count(gguf_win, VARIANT_A_HEADER)
        h_b_tok = llama_tokenize_count(gguf_win, VARIANTS_BC[lc]["B_header"])
        h_c_tok = llama_tokenize_count(gguf_win, VARIANTS_BC[lc]["C_header"])

        f_a_tok = llama_tokenize_count(gguf_win, format_footer_a(q))
        f_b_tok = llama_tokenize_count(gguf_win, VARIANTS_BC[lc]["B_footer_fn"](q))
        f_c_tok = llama_tokenize_count(gguf_win, VARIANTS_BC[lc]["C_footer_fn"](q))

        full_a = llama_tokenize_count(gguf_win, p_a)
        full_b = llama_tokenize_count(gguf_win, p_b)
        full_c = llama_tokenize_count(gguf_win, p_c)

        wrapper_budget_rows.append({
            "language_code": lc,
            "sample_prompt_id": sample_p["prompt_id"],
            "header_A_tokens": h_a_tok,
            "header_B_tokens": h_b_tok,
            "header_C_tokens": h_c_tok,
            "footer_A_tokens": f_a_tok,
            "footer_B_tokens": f_b_tok,
            "footer_C_tokens": f_c_tok,
            "full_prompt_A_tokens": full_a,
            "full_prompt_B_tokens": full_b,
            "full_prompt_C_tokens": full_c,
            "delta_B_minus_A_exact": full_b - full_a,
            "delta_C_minus_A_exact": full_c - full_a,
        })

    with (OUT_DIR / "prompt_variants_token_budget.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wrapper_budget_rows[0].keys()))
        w.writeheader()
        w.writerows(wrapper_budget_rows)

    # Now compute exact budget headroom & overflow count across all 540 prompts using exact header/footer shifts verified per question
    delta_by_lq = {}
    for lc in PILOT_LANGS:
        # Collect unique questions (10 per lang)
        seen_q = {}
        for p in prompts_all:
            if p["language_code"] == lc and p["question_id"] not in seen_q:
                seen_q[p["question_id"]] = p["question"]
        # Header delta (constant per language) verified cleanly:
        # Compare header + "[Document x]\n" and "\n\n" + footer boundaries using full prompt for one item, plus per-question footer
        h_a_tok = llama_tokenize_count(gguf_win, VARIANT_A_HEADER + "[Document x]")
        h_b_tok = llama_tokenize_count(gguf_win, VARIANTS_BC[lc]["B_header"] + "[Document x]")
        h_c_tok = llama_tokenize_count(gguf_win, VARIANTS_BC[lc]["C_header"] + "[Document x]")
        dh_b = h_b_tok - h_a_tok
        dh_c = h_c_tok - h_a_tok
        for qid, q in seen_q.items():
            # Include preceding "\n\n" boundary exact match! Wait: format_footer starts with "\n\n", preceded by doc text
            fa_tok = llama_tokenize_count(gguf_win, "x." + format_footer_a(q))
            fb_tok = llama_tokenize_count(gguf_win, "x." + VARIANTS_BC[lc]["B_footer_fn"](q))
            fc_tok = llama_tokenize_count(gguf_win, "x." + VARIANTS_BC[lc]["C_footer_fn"](q))
            delta_by_lq[(lc, qid)] = {
                "delta_B": dh_b + (fb_tok - fa_tok),
                "delta_C": dh_c + (fc_tok - fa_tok),
            }

    # Verify delta_by_lq matches full prompt deltas 100% on the 3 samples in wrapper_budget_rows
    for wr in wrapper_budget_rows:
        sp = next(p for p in prompts_all if p["prompt_id"] == wr["sample_prompt_id"])
        d_pred = delta_by_lq[(wr["language_code"], sp["question_id"])]
        assert d_pred["delta_B"] == wr["delta_B_minus_A_exact"], (d_pred, wr)
        assert d_pred["delta_C"] == wr["delta_C_minus_A_exact"], (d_pred, wr)

    overflow_stats = defaultdict(lambda: {"n": 0, "b_exceeds_target": 0, "c_exceeds_target": 0, "b_exceeds_ctx": 0, "c_exceeds_ctx": 0})
    for p in prompts_all:
        lc = p["language_code"]
        qid = p["question_id"]
        d = delta_by_lq[(lc, qid)]
        base_tok = int(p["llama_cpp_prompt_tokens"])
        target_b = int(p["target_prompt_budget"])  # seq_len - 64
        ctx_alloc = int(p["configured_context_allocation"])
        b_tok = base_tok + d["delta_B"]
        c_tok = base_tok + d["delta_C"]
        for key in ("ALL", lc):
            st = overflow_stats[key]
            st["n"] += 1
            if b_tok > target_b:
                st["b_exceeds_target"] += 1
            if c_tok > target_b:
                st["c_exceeds_target"] += 1
            if b_tok > ctx_alloc:
                st["b_exceeds_ctx"] += 1
            if c_tok > ctx_alloc:
                st["c_exceeds_ctx"] += 1

    # ---------------- TASK 5: Development (10 pilot groups) vs Validation (8 remaining groups) ----------------
    def norm_nfc_str(t):
        return norm_nfc(t)

    common_qids = sorted(set.intersection(*[set(all_dev[c].keys()) for c in LANGUAGES]))
    hi_groups = defaultdict(list)
    for qid in common_qids:
        h16 = hashlib.sha256(norm_nfc_str(all_dev["hi"][qid]["context"]).encode("utf-8")).hexdigest()[:16]
        hi_groups[h16].append(qid)

    pilot_design = list(csv.DictReader(PILOT_DESIGN_CSV.open(encoding="utf-8")))
    pilot_hashes = {r["passage_group_hash16"]: r["question_id"] for r in pilot_design}

    group_rows = []
    for idx, (h16, qids) in enumerate(sorted(hi_groups.items()), 1):
        split = "prompt_development_10groups" if h16 in pilot_hashes else "prompt_validation_8groups"
        pilot_qid = pilot_hashes.get(h16, "")
        sub_bn = sum(boundary_contains(norm_nfc(all_dev["bn"][q]["context"]), norm_nfc(all_dev["bn"][q]["answers"][0]["text"])) for q in qids)
        sub_hi = sum(boundary_contains(norm_nfc(all_dev["hi"][q]["context"]), norm_nfc(all_dev["hi"][q]["answers"][0]["text"])) for q in qids)
        sub_ta = sum(boundary_contains(norm_nfc(all_dev["ta"][q]["context"]), norm_nfc(all_dev["ta"][q]["answers"][0]["text"])) for q in qids)
        all3 = sum(
            all(boundary_contains(norm_nfc(all_dev[lc][q]["context"]), norm_nfc(all_dev[lc][q]["answers"][0]["text"])) for lc in PILOT_LANGS)
            for q in qids
        )
        group_rows.append({
            "dev_group_index": f"dev-grp-{idx:02d}",
            "passage_group_hash16": h16,
            "allocation": split,
            "selected_pilot_question_id": pilot_qid,
            "n_common_questions_10langs": len(qids),
            "bn_exact_substr_questions": sub_bn,
            "hi_exact_substr_questions": sub_hi,
            "ta_exact_substr_questions": sub_ta,
            "all3_exact_substr_questions": all3,
            "question_ids": ";".join(sorted(qids)),
        })

    with (OUT_DIR / "dev_vs_validation_passage_groups.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader()
        w.writerows(group_rows)

    # Save master JSON summary for exact cross-checking
    summary_json = {
        "task1_259_overall": summary_rows[0],
        "task1_329_all_valid_ascii_count": len([r for r in rows if r["is_malformed_or_ambiguous"] == "False" and r["has_ascii_latin_ext"] == "True"]),
        "task2_empty_total": len(empties),
        "task2_empty_subtypes": dict(empty_subtype_counts),
        "task2_unbracketed_doc_leaks": len(unbracketed_doc),
        "task2_long_nonloop_total": len(long_nonloop),
        "task2_long_nonloop_le8k": len(long_nonloop_le8k),
        "task2_long_nonloop_le8k_f1pos": len(long_nonloop_le8k_f1pos),
        "task2_dev_all_bn_hi_ta_questions": len(all_bn_hi_ta_gold_lens),
        "task2_dev_gold_gt12w": len(gold_gt12w),
        "task2_dev_gold_gt120c": len(gold_gt120c),
        "task3_mismatch_pairs": len(mismatch_rows),
        "task3_cause_counts": dict(Counter(r["mismatch_cause"] for r in mismatch_rows)),
        "task4_wrapper_budgets": wrapper_budget_rows,
        "task4_overflow_across_540_existing_prompts": dict(overflow_stats),
        "task5_dev_groups": sum(1 for g in group_rows if g["allocation"] == "prompt_development_10groups"),
        "task5_val_groups": sum(1 for g in group_rows if g["allocation"] == "prompt_validation_8groups"),
        "task5_val_questions_per_lang": sum(g["n_common_questions_10langs"] for g in group_rows if g["allocation"] == "prompt_validation_8groups"),
    }
    (OUT_DIR / "diagnostic_summary.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary_json, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
