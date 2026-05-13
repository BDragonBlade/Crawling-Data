import re
from bs4 import BeautifulSoup

def clean_typography(text):
    """Transforms erratic web typography into normalized ASCII characters."""
    if not text:
        return ""
    
    # 1. Normalize smart quotes, curly apostrophes, and long hyphens
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("—", " - ").replace("–", " - ")
    
    # 2. Strip away accidental multiple blank spaces or hidden tabs
    text = re.sub(r'[ \t]+', ' ', text)
    
    return text.strip()

def extract_text(html_content):
    """Targets and cleans the explicit narrative text layer from AO3 HTML."""
    if not html_content:
        return []
        
    soup = BeautifulSoup(html_content, 'html.parser')
    clean_paragraphs = []
    
    # 1. CRITICAL: Target AO3's core story body element container
    # This automatically discards navbars, headers, footers, and comment blocks
    story_body = soup.find(id="workskin")
    
    if not story_body:
        # Fallback if id changes: check the general user stuff element
        story_body = soup.find(class_="userstuff")
        
    if story_body:
        # Find every paragraph block within the targeted story framework
        paragraphs = story_body.find_all('p')
        
        for p in paragraphs:
            # Extract plain text while discarding internal formatting tags like <em> or <strong>
            raw_text = p.get_text()
            
            # Apply our typographical standardization step
            cleaned_text = clean_typography(raw_text)
            
            # Verify paragraph contains valid narrative value (skips blank formatting rows)
            # Author notes or system messages often have fewer than 4 characters
            if len(cleaned_text) > 4:
                clean_paragraphs.append(cleaned_text)
                
    return clean_paragraphs
