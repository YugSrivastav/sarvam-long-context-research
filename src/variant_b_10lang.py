"""Ten-language Variant B prompt templates and metadata (frozen bn/hi/ta preserved verbatim).

Preserves bn, hi, ta Variant B headers and footers verbatim from
src/build_ablation_prompts_v2.py / results/ablation_v3/prompt_variants_v3.jsonl
and defines natural formal-register Variant B templates for:
  gu (Gujarati), kn (Kannada), ml (Malayalam), mr (Marathi),
  or (Odia), pa (Punjabi), te (Telugu).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ablation_prompts_v2 as b2  # noqa: E402

LANGS_10 = ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]

LANG_NAMES_10 = {
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "or": "Odia",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}

VARIANT_B_10LANG = {
    # Frozen verbatim templates from ablation_v3 (unchanged)
    "bn": b2.VARIANT_SPECS["bn"]["B"],
    "hi": b2.VARIANT_SPECS["hi"]["B"],
    "ta": b2.VARIANT_SPECS["ta"]["B"],
    # Seven newly localized formal-register Variant B templates
    "gu": {
        "header": (
            "ફક્ત આપેલા દસ્તાવેજોના આધારે જ પ્રશ્નનો ઉત્તર આપો. "
            "દસ્તાવેજોમાંથી સીધો સંક્ષિપ્ત ઉત્તર આપો. "
            'જો ઉત્તર દસ્તાવેજોમાં ઉપલબ્ધ ન હોય, તો "મળ્યું નથી" લખો.\n\n'
            "દસ્તાવેજો:\n"
        ),
        "footer_fn": lambda q: f"\n\nપ્રશ્ન: {q}\nઉત્તર (દસ્તાવેજોમાંથી સંક્ષિપ્ત શબ્દસમૂહ):",
        "not_found_token": "મળ્યું નથી",
        "provenance": "draft_v1_reviewed_model_assisted",
    },
    "kn": {
        "header": (
            "ನೀಡಲಾದ ದಾಖಲೆಗಳ ಆಧಾರದ ಮೇಲೆ ಮಾತ್ರ ಪ್ರಶ್ನೆಗೆ ಉತ್ತರಿಸಿ. "
            "ದಾಖಲೆಗಳಿಂದ ನೇರವಾಗಿ ಸಂಕ್ಷಿಪ್ತ ಉತ್ತರವನ್ನು ನೀಡಿ. "
            'ಉತ್ತರವು ದಾಖಲೆಗಳಲ್ಲಿ ಇಲ್ಲದಿದ್ದರೆ, "ಕಂಡುಬಂದಿಲ್ಲ" ಎಂದು ಬರೆಯಿರಿ.\n\n'
            "ದಾಖಲೆಗಳು:\n"
        ),
        "footer_fn": lambda q: f"\n\nಪ್ರಶ್ನೆ: {q}\nಉತ್ತರ (ದಾಖಲೆಗಳಿಂದ ಸಂಕ್ಷಿಪ್ತ ಪದಗುಚ್ಛ):",
        "not_found_token": "ಕಂಡುಬಂದಿಲ್ಲ",
        "provenance": "draft_v1_reviewed_model_assisted",
    },
    "ml": {
        "header": (
            "നൽകിയിട്ടുള്ള രേഖകളുടെ അടിസ്ഥാനത്തിൽ മാത്രം ചോദ്യത്തിന് ഉത്തരം നൽകുക. "
            "രേഖകളിൽ നിന്ന് നേരിട്ട് ഒരു ഹ്രസ്വമായ ഉത്തരം നൽകുക. "
            'ഉത്തരം രേഖകളിൽ ഇല്ലെങ്കിൽ, "കണ്ടെത്തിയില്ല" എന്ന് എഴുതുക.\n\n'
            "രേഖകൾ:\n"
        ),
        "footer_fn": lambda q: f"\n\nചോദ്യം: {q}\nഉത്തരം (രേഖകളിൽ നിന്നുള്ള ഹ്രസ്വമായ വാക്യാംശം):",
        "not_found_token": "കണ്ടെത്തിയില്ല",
        "provenance": "draft_v1_reviewed_model_assisted",
    },
    "mr": {
        "header": (
            "केवळ दिलेल्या दस्तऐवजांच्या आधारे प्रश्नाचे उत्तर द्या. "
            "दस्तऐवजांमधून थेट एक संक्षिप्त उत्तर द्या. "
            'जर उत्तर दस्तऐवजांमध्ये नसेल, तर "सापडले नाही" असे लिहा.\n\n'
            "दस्तऐवज:\n"
        ),
        "footer_fn": lambda q: f"\n\nप्रश्न: {q}\nउत्तर (दस्तऐवजांमधून संक्षिप्त शब्दसमूह):",
        "not_found_token": "सापडले नाही",
        "provenance": "draft_v1_reviewed_model_assisted",
    },
    "or": {
        "header": (
            "କେବଳ ପ୍ରଦତ୍ତ ଦଲିଲଗୁଡ଼ିକର ଆଧାରରେ ପ୍ରଶ୍ନର ଉତ୍ତର ଦିଅନ୍ତୁ। "
            "ଦଲିଲଗୁଡ଼ିକରୁ ସିଧାସଳଖ ଏକ ସଂକ୍ଷିପ୍ତ ଉତ୍ତର ଦିଅନ୍ତୁ। "
            'ଯଦି ଉତ୍ତର ଦଲିଲଗୁଡ଼ିକରେ ନାହିଁ, ତେବେ "ମିଳିଲା ନାହିଁ" ଲେଖନ୍ତୁ।\n\n'
            "ଦଲିଲଗୁଡ଼ିକ:\n"
        ),
        "footer_fn": lambda q: f"\n\nପ୍ରଶ୍ନ: {q}\nଉତ୍ତର (ଦଲିଲଗୁଡ଼ିକରୁ ସଂକ୍ଷିಪ್ત ବାକ୍ୟାଂଶ):",
        "not_found_token": "ମିଳିଲା ନାହିଁ",
        "provenance": "draft_v1_reviewed_model_assisted",
    },
    "pa": {
        "header": (
            "ਸਿਰਫ਼ ਦਿੱਤੇ ਗਏ ਦਸਤਾਵੇਜ਼ਾਂ ਦੇ ਆਧਾਰ 'ਤੇ ਸਵਾਲ ਦਾ ਜਵਾਬ ਦਿਓ। "
            "ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚੋਂ ਸਿੱਧਾ ਇੱਕ ਸੰਖੇਪ ਜਵਾਬ ਦਿਓ। "
            'ਜੇਕਰ ਜਵਾਬ ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚ ਮੌਜੂਦ ਨਹੀਂ ਹੈ, ਤਾਂ "ਨਹੀਂ ਮਿਲਿਆ" ਲਿਖੋ।\n\n'
            "ਦਸਤਾਵੇਜ਼:\n"
        ),
        "footer_fn": lambda q: f"\n\nਸਵਾਲ: {q}\nਜਵਾਬ (ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚੋਂ ਸੰਖੇਪ ਵਾਕੰਸ਼):",
        "not_found_token": "ਨਹੀਂ ਮਿਲਿਆ",
        "provenance": "draft_v1_reviewed_model_assisted",
    },
    "te": {
        "header": (
            "ఇచ్చిన పత్రాల ఆధారంగా మాత్రమే ప్రశ్నకు సమాధానం ఇవ్వండి. "
            "పత్రాల నుండి నేరుగా ఒక సంక్షిప్త సమాధానం ఇవ్వండి. "
            'సమాధానం పత్రాలలో లేకపోతే, "కనుగొనబడలేదు" అని రాయండి.\n\n'
            "పత్రాలు:\n"
        ),
        "footer_fn": lambda q: f"\n\nప్రశ్న: {q}\nసమాధానం (పత్రాల నుండి సంక్షిప్త పదబంధం):",
        "not_found_token": "కనుగొనబడలేదు",
        "provenance": "draft_v1_reviewed_model_assisted",
    },
}

# Pre-registered Variant B+ (Clauses 1-3 + explicit Clauses 4-5) ONLY as documented alternative
# reference if explicit language-lock & source-form exception clauses are requested across all 10 langs.
# NOT active by default because bn/hi/ta frozen Variant B uses 3 clauses.
VARIANT_B_PLUS_REFERENCE_ENGLISH = (
    "Answer the question using only the information in the provided documents. "
    "Give a concise answer directly from the documents in the language of the question, "
    "preserving source-form numbers, dates, proper names, acronyms, Roman numerals, and technical terms where appropriate. "
    'If the answer is not in the documents, respond with "Not found".\n\nDocuments:\n'
)
