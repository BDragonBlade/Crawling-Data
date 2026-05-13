import csv
import numpy as np
import json

def save_to_csv(features, labels, filename="dataset.csv"):
    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Write your table headers
        writer.writerow(["Entity Text", "Label"])
        
        # Zip and write your paired data elements row by row
        for feature, label in zip(features, labels):
            writer.writerow([feature, label])
            
    print(f"Dataset successfully saved to {filename}")



def save_to_numpy(features, labels):
    # Convert standard Python lists into highly optimized NumPy arrays
    features_array = np.array(features)
    labels_array = np.array(labels)
    
    # Save the files directly to your current project directory
    np.save("features.npy", features_array)
    np.save("labels.npy", labels_array)
    
    print("Dataset successfully saved as features.npy and labels.npy")


def save_to_json(features, labels, filename="dataset.json"):
    # Structure data into a list of dictionaries for clean LLM/SLM ingestion
    dataset_list = []
    for feature, label in zip(features, labels):
        dataset_list.append(
            {
                "Context": feature,
                "Choice": label,
            }  # Maps features/labels to structured text keys
        )

    # Write out the completed list as a single formatted JSON file
    with open(filename, mode="w", encoding="utf-8") as f:
        # indent=4 creates human-readable spacing; remove if file size is too massive
        json.dump(dataset_list, f, ensure_ascii=False, indent=4)
    print(f"Dataset successfully saved to {filename}")