import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from model import ModelX

def load_trained_model():
    """Load the trained model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load checkpoint with weights_only=False for compatibility
    print("Loading trained model...")
    checkpoint = torch.load('trained_model.pt', map_location=device, weights_only=False)

    # Get model args and tokenizer
    model_args = checkpoint['model_args']
    tokenizer = checkpoint['tokenizer']

    # Create and load model
    model = ModelX(model_args).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded on {device}")
    return model, tokenizer, device

def generate_text(model, tokenizer, device, prompt, max_length=100, temperature=0.8):
    """Generate text from a prompt"""
    model.eval()

    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)

    print(f"Generating text for prompt: '{prompt}'")
    print("-" * 50)

    with torch.no_grad():
        for _ in range(max_length):
            # Get model output
            output = model(input_ids)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output

            # Get next token logits
            next_token_logits = logits[0, -1, :] / temperature

            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            # Add to sequence
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

            # Check for end token
            if next_token.item() == tokenizer.eos_token_id:
                break

    # Decode generated text
    generated_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    return generated_text

def test_model():
    """Test the trained model with various prompts"""

    # Load model
    model, tokenizer, device = load_trained_model()

    # Test prompts
    test_prompts = [
        "Once upon a time",
        "The little girl",
        "In a magical forest",
        "The brave knight",
        "One day, a cat"
    ]

    print("Testing model with different prompts...\n")

    for i, prompt in enumerate(test_prompts, 1):
        print(f"Test {i}:")
        generated = generate_text(model, tokenizer, device, prompt, max_length=50, temperature=0.8)
        print(f"Generated: {generated}\n")
        print("=" * 60)
        print()

def interactive_test():
    """Interactive testing - user can input prompts"""

    # Load model
    model, tokenizer, device = load_trained_model()

    print("Interactive mode - Enter prompts to generate stories!")
    print("Type 'quit' to exit\n")

    while True:
        prompt = input("Enter your prompt: ")

        if prompt.lower() == 'quit':
            break

        if prompt.strip():
            try:
                generated = generate_text(model, tokenizer, device, prompt, max_length=100, temperature=0.8)
                print(f"\nGenerated story:\n{generated}\n")
                print("-" * 60)
            except Exception as e:
                print(f"Error generating text: {e}")
        else:
            print("Please enter a valid prompt!")

def calculate_perplexity():
    """Calculate perplexity on a few test sentences"""
    model, tokenizer, device = load_trained_model()

    test_sentences = [
        "The cat sat on the mat.",
        "Once upon a time, there was a little girl.",
        "The sun was shining brightly in the sky."
    ]

    print("Calculating perplexity on test sentences...")

    total_loss = 0
    total_tokens = 0

    model.eval()
    with torch.no_grad():
        for sentence in test_sentences:
            # Tokenize
            input_ids = tokenizer.encode(sentence, return_tensors='pt').to(device)

            # Get model output
            output = model(input_ids)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output

            # Calculate loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            total_loss += loss.item() * (input_ids.size(1) - 1)
            total_tokens += input_ids.size(1) - 1

            print(f"Sentence: '{sentence}' - Loss: {loss.item():.4f}")

    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss))

    print(f"\nAverage Loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.4f}")

def main():
    """Main testing function"""
    print("=" * 60)
    print("TESTING TRAINED MISTRAL MODEL")
    print("=" * 60)

    try:
        # Run automatic tests
        print("\n1. Running automatic tests...")
        test_model()

        # Calculate perplexity
        print("\n2. Calculating perplexity...")
        calculate_perplexity()

        # Interactive mode
        print("\n3. Starting interactive mode...")
        interactive_test()

    except FileNotFoundError:
        print("Error: 'trained_model.pt' not found!")
        print("Make sure you have trained the model first by running the training script.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()