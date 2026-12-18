import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoTokenizer

REPO = "abhinand/tamil-llama-7b-instruct-v0.2"
tok = AutoTokenizer.from_pretrained(REPO)
print("class:", type(tok).__name__, "| vocab:", tok.vocab_size)
print("bos:", tok.bos_token, "| eos:", tok.eos_token, "| pad:", tok.pad_token)
print("is_fast:", tok.is_fast)

SYS = ("கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு துல்லியமாகவும் சுருக்கமாகவும் "
       "பதிலளிக்கவும். பதில் பத்தியில் இல்லை எனில், 'பதில் இல்லை.' என எழுதவும்.")
PASSAGE = ("பன்னாட்டு உலக பழங்குடிகள் நாள் (International Day of the World's "
           "Indigenous Peoples) உலகப் பழங்குடியின மக்களின் உரிமைகளைப் பாதுகாக்கவும் "
           "விழிப்புணர்வை ஏற்படுத்தவும் ஒவ்வொரு ஆண்டும் ஆகத்து 9 அன்று அனாதிக்கப்படுகிறது.")
Q = "மனித உரிமைகள் பற்றிய ஐக்கிய நாடுகள் பிரகடனம் எந்த ஆண்டில் ஏற்றுக்கொள்ளப்பட்டது?"
ANSWER = "1994 ஆண்டு இல் ஏற்றுக்கொள்ளப்பட்டது."
MARKER = "பதில் இல்லை."

print("\n--- round-trip integrity (decode(encode(x)) == x ?) ---")
for name, s in [("system", SYS), ("passage", PASSAGE), ("question", Q),
                ("gold-ish answer", ANSWER), ("abstain marker", MARKER)]:
    ids = tok(s, add_special_tokens=False)["input_ids"]
    rt = tok.decode(ids, skip_special_tokens=True)
    ok = rt.strip() == s.strip()
    print(f"  {name:<16} chars={len(s):>4} tokens={len(ids):>4} "
          f"chars/token={len(s) / len(ids):.2f} roundtrip={'OK' if ok else 'BROKEN'}")
    if not ok:
        print(f"      got: {rt[:120]!r}")

print("\n--- marker tokenization ---")
print(f"  {MARKER!r} -> {tok(MARKER, add_special_tokens=False)['input_ids']}")
print(f"  pieces: {tok.tokenize(MARKER)}")

print("\n--- do Tamil letters survive as single pieces? ---")
for w in ["பதில்", "இல்லை", "எழுதவும்", "பத்தி", "கேள்வி", "1994", "ஆண்டு"]:
    pieces = tok.tokenize(w)
    print(f"  {w!r:<12} -> {len(pieces)} pieces {pieces}")

print("\n--- full Alpaca prompt, exactly as script 09 builds it ---")
prompt = f"{SYS}\n\n### Instruction:\nபத்தி: {PASSAGE}\n\nகேள்வி: {Q}\n\n### Response:\n"
ids = tok(prompt)["input_ids"]
print(f"  prompt tokens = {len(ids)}  (context budget 4096-150-64 = 3882)")
print(f"  first 12 pieces: {tok.convert_ids_to_tokens(ids)[:12]}")
print(f"  last  12 pieces: {tok.convert_ids_to_tokens(ids)[-12:]}")
print("\n--- prompt preview ---")
print(prompt)