import csv
from collections import Counter
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import words


def generate_character_chart(cleaned_names):
    

    # 3. Get the Top 15 characters
    name_counts = Counter(cleaned_names)
    top_15 = name_counts.most_common(20)
    
    # Separate names and counts for plotting (reverse them so highest is at the top)
    characters = [item[0] for item in top_15][::-1]
    mentions = [item[1] for item in top_15][::-1]

    # 4. Build the Plot
    plt.figure(figsize=(12, 7))
    
    # Create horizontal bars with a clean color profile
    bars = plt.barh(characters, mentions, color="#4A90E2", edgecolor="grey")
    
    # Add styling elements
    plt.title("Top 15 Most Mentioned Characters", fontsize=16, fontweight="bold", pad=20)
    plt.xlabel("Number of Mentions", fontsize=12, labelpad=10)
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    
    # Add value labels to the end of each bar
    for bar in bars:
        width = bar.get_width()
        plt.text(width + (width * 0.01), bar.get_y() + bar.get_height()/2, 
                 f'{int(width):,}', 
                 va='center', ha='left', fontsize=10, fontweight="bold")

    plt.tight_layout()
    
    # 5. Save the image to your project directory
    output_image = "character_frequency_chart.png"
    plt.savefig(output_image, dpi=300)
    print(f"Chart successfully generated and saved as '{output_image}'!")
    plt.show()

if __name__ == "__main__":
    generate_character_chart()
