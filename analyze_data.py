import csv
from collections import Counter
import nltk
from nltk.corpus import words, names
from visualize_results import generate_character_chart

# Automatically download the English dictionary helper if missing
try:
    nltk.data.find('corpora/words')
    nltk.data.find('corpora/names')
except LookupError:
    nltk.download('words')
    nltk.download('names')

# Create a fast-lookup set of standard lowercase English words
ENGLISH_DICTIONARY = set(w.lower() for w in words.words())
VALID_FIRST_NAMES = set(n.lower() for n in names.words())

def analyze_and_clean_dataset(filename="dataset.csv"):
    raw_names = []
    
    # 1. Load the raw extractions
    with open(filename, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # Skip CSV header
        for row in reader:
            if row:
                raw_names.append(row[0].strip())

    cleaned_character_names = []
    
    # 2. Context & Dictionary Filtering
    # Common structural story words that slip past filters
    story_noise = {
        "chapter", "work", "author", "note", "summary", "archive", "user", 
        "today", "tomorrow", "yesterday", "morning", "night", "day", "week"
    }
    
    for name in raw_names:
        name_lower = name.lower()
        
        if name_lower in VALID_FIRST_NAMES:
            cleaned_character_names.append(name)
            continue 

        # Rule A: Skip single-word capitalized text if it's just a standard dictionary word 
        # (e.g., "Suddenly", "Walking", "Then"). Real names like "Harry" or "Percy" 
        # are generally not in a standard lowercase dictionary.
        if " " not in name and name_lower in ENGLISH_DICTIONARY:
            continue
            
        # Rule B: Skip explicit story-formatting words
        if name_lower in story_noise:
            continue
            
        # Rule C: Keep multi-word entities (like "Percy Jackson") or valid names
        cleaned_character_names.append(name)

    # 3. Calculate Frequencies on the Cleaned Data
    final_counts = Counter(cleaned_character_names)
    
    print("=== Cleaned Character Analysis ===")
    print(f"Filtered out {len(raw_names) - len(cleaned_character_names)} non-name words.\n")
    print(f"{'Rank':<5} | {'Cleaned Character Name':<30} | {'Mentions':<10}")
    print("-" * 53)
    
    for rank, (name, count) in enumerate(final_counts.most_common(20), 1):
        print(f"{rank:<5} | {name:<30} | {count:<10}")
    
    generate_character_chart(final_counts)


if __name__ == "__main__":
    analyze_and_clean_dataset()
