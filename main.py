import csv
from web_scraper import scrape_website
from text_extraction import extract_text
from data_preprocessing import preprocess_text
from dataset_generator import generate_dataset
from train_generative_ai import train_ai
from gen_story import generate_text
def main():
    # 1. Target URL
    url = ["https://archiveofourown.org/works/51347758?view_full_work=true",
           "https://archiveofourown.org/works/37490698?view_full_work=true",
           "https://archiveofourown.org/works/1907553?view_full_work=true",
           "https://archiveofourown.org/works/59883844?view_full_work=true"]
    
    # 2. Fetch HTML raw data
    print("Initiating network scraper...")
    html_content = ""
    for i in range(len(url)):
        html_content += scrape_website(url[i])
    
    # 3. Parse content out of the web elements
    print("Extracting text layers...")
    text = extract_text(html_content)
    
    if not text:
        print("Error: No text content extracted. Check your scraper or selector.")
        return

    print(f"Streaming {len(text)} paragraph text fragments to the pipeline...")
    
    # 4. Filter text across multi-core framework
    preprocessed_data = preprocess_text(text)
    
    # 5. Route to our new generative text processor block
    features, labels = generate_dataset(preprocessed_data)
    
    # 6. Save full contextual text content to your project directory
    if len(features) > 0:
        output_file = "dataset.csv"
        print(f"Writing {len(features)} full narrative text blocks to {output_file}...")
        
        try:
            with open(output_file, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Narrative_Text", "Label"])  # Generative dataset header row
                
                for feat, lab in zip(features, labels):
                    writer.writerow([feat, lab])
                    
            print(f"\nSUCCESS! Updated generative training file saved as: {output_file}")
            print("You are now ready to run 'train_generative_ai.py'")
            
        except Exception as e:
            print(f"Failed to write file due to Windows error: {e}")
    else:
        print("File save skipped because the generated generative dataset is empty.")

"""     print("\nPipeline complete! You can now run 'train_generative_ai.py' to train your custom story AI model.")
    train_ai()  # Automatically start training after dataset generation

    print("\nNow you can run 'gen_story.py' to generate new text based on your trained model!")

    generate_text("There is a new character added to the story named Josh adopted son of Hestia", length=400, temperature=0.5) """

if __name__ == "__main__":
    main()
