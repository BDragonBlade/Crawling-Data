import spacy
from tqdm import tqdm

# Load the model with only the components required for basic tokenization and formatting
nlp = spacy.load("en_core_web_sm")

def preprocess_text(text_list):
    if not text_list:
        return []
    
    # 1. OPTIMIZATION: Pack text fragments into larger structural blocks
    # This prevents Windows from bottlenecking on cross-core communication
    chunk_size = 500
    grouped_text = [
        "\n".join(text_list[i : i + chunk_size]) 
        for i in range(0, len(text_list), chunk_size)
    ]
    
    print(f"Optimized Layout: Packed {len(text_list)} raw inputs into {len(grouped_text)} generative training blocks.")
    preprocessed_paragraphs = []
    
    # 2. OPTIMIZATION: Disable heavy linguistic modules (Parser, NER)
    # Since we are keeping raw prose text, disabling these speeds up the pipeline up to 10x
    with nlp.select_pipes(disable=["parser", "ner"]):
        
        # 3. Stream text blocks across all 8 CPU cores simultaneously
        for doc in nlp.pipe(tqdm(grouped_text, desc="Generative Text Alignment"), batch_size=20, n_process=-1):
            
            # 4. Re-split the large processed document block back into individual paragraphs
            # This preserves original author carriage returns and paragraph spacing
            paragraphs = doc.text.split("\n")
            
            for p in paragraphs:
                cleaned_p = p.strip()
                # Only keep paragraphs that contain meaningful narrative context (ignore empty spacing tokens)
                if len(cleaned_p) > 10:
                    preprocessed_paragraphs.append(cleaned_p)
                    
    return preprocessed_paragraphs
