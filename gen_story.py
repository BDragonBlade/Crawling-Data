import torch
import torch.nn as nn
import numpy as np
import sys

# 1. Force the script to utilize your 8 physical computing cores efficiently
device = torch.device("cpu")
torch.set_num_threads(8)
torch.set_num_interop_threads(8)
from train_generative_ai import CustomGenerativeAI  # Import the model architecture from the training script

def generate_text(prompt, length=400, temperature=0.5):
    """
    Loads your saved weights file and generates a new text block 
    starting from your custom character prompt input.
    """
    # 1. Safely load the saved training weights and vocabulary index files
    try:
        checkpoint = torch.load("custom_story_ai.pt", map_location=device, weights_only=False)
    except FileNotFoundError:
        print("\n[ERROR]: 'custom_story_ai.pt' file not found in this folder!")
        print("Please ensure you let the training script hit at least batch 250 to save a weights file.")
        return

    char_to_int = checkpoint['char_to_int']
    int_to_char = checkpoint['int_to_char']
    vocab_size = len(char_to_int)

    # 2. Rebuild the model architecture and map the learned weights to it
    model = CustomGenerativeAI(vocab_size).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # Put the model into evaluation mode (turns off training changes)

    generated_text = prompt
    hidden = None

    print(f"\nInitial Input Prompt: '{prompt}'")
    print("Generating narrative text block...\n" + "="*50)
    
    # Print the prompt to the terminal line first without jumping to a new line
    sys.stdout.write(prompt)
    sys.stdout.flush()

    with torch.no_grad():
        # 3. Prime the internal LSTM memory banks with your input prompt characters
        for char in prompt[:-1]:
            if char in char_to_int:
                x = torch.tensor([[char_to_int[char]]], dtype=torch.long).to(device)
                _, hidden = model(x, hidden)

        # 4. Predict the upcoming characters one by one loop track
        current_char = prompt[-1]
        for _ in range(length):
            if current_char not in char_to_int:
                current_char = ' '  # Fallback to space if character is unknown

            x = torch.tensor([[char_to_int[current_char]]], dtype=torch.long).to(device)
            outputs, hidden = model(x, hidden)

            # Apply temperature scaling to control creativity vs spelling accuracy
            output_dist = outputs[0, -1, :].div(temperature).exp()
            predicted_index = torch.multinomial(output_dist, 1).item()

            next_char = int_to_char[predicted_index]

            # Print characters live as the CPU calculates them
            sys.stdout.write(next_char)
            sys.stdout.flush()

            generated_text += next_char
            current_char = next_char

        # Continue generating until we hit a sentence-ending punctuation
        while current_char not in '.!?\n' and len(generated_text) - len(prompt) < length * 2:
            if current_char not in char_to_int:
                current_char = ' '

            x = torch.tensor([[char_to_int[current_char]]], dtype=torch.long).to(device)
            outputs, hidden = model(x, hidden)

            output_dist = outputs[0, -1, :].div(temperature).exp()
            predicted_index = torch.multinomial(output_dist, 1).item()

            next_char = int_to_char[predicted_index]

            sys.stdout.write(next_char)
            sys.stdout.flush()

            generated_text += next_char
            current_char = next_char

    print("\n" + "="*50 + "\n[Text Generation Complete]")

if __name__ == "__main__":
    print("Welcome to the Story Generator!")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            prompt = input("Enter your prompt: ").strip()

            if prompt.lower() == 'quit':
                print("Exiting story generator. Goodbye!")
                break

            if not prompt:
                print("Please enter a non-empty prompt.\n")
                continue

            generate_text(prompt=prompt, length=350, temperature=0.5)
            print()
        except KeyboardInterrupt:
            print("\n\nExiting story generator. Goodbye!")
            break
