def generate_dataset(preprocessed_data):
    """
    Takes the cleaned text blocks from the preprocessing step
    and formats them as full contextual paragraphs for generative training.
    """
    features = []
    labels = []
    
    print("Formatting dataset for Generative AI Training...")
    
    # preprocessed_data contains our filtered narrative sentences and paragraphs
    for paragraph in preprocessed_data:
        # Clean text boundaries and eliminate empty string anomalies
        cleaned_paragraph = paragraph.strip()
        
        # Ensure the paragraph contains actual story content (at least 15 characters long)
        if len(cleaned_paragraph) > 15:
            # For generative models, the input feature is the raw text block itself
            features.append(cleaned_paragraph)
            # The label is a duplicate tracking placeholder (used to keep your main script structure intact)
            labels.append("STORY_TEXT")
                
    print(f"Generated dataset with {len(features)} full narrative text blocks.")
    return features, labels
