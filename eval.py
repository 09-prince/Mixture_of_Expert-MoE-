import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from collections import defaultdict
import json
from tqdm import tqdm

# Import your model (MistralModel should be defined in your codebase)
from model import ModelX as MistralModel

class ModelEvaluator:
    """
    Class for evaluating a trained Mistral MoE model on TinyStories dataset.
    Provides:
      - Perplexity calculation
      - BLEU score evaluation
      - Expert usage tracking (for MoE)
      - Visualization of expert usage
      - Text generation for qualitative analysis
    """

    def __init__(self, model_path):
        """
        Initialize evaluator by loading the trained model and tokenizer.

        Args:
            model_path (str): Path to saved model checkpoint (.pt file).
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load checkpoint
        print("Loading trained model...")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # Restore args, tokenizer, and model
        self.model_args = checkpoint['model_args']
        self.tokenizer = checkpoint['tokenizer']
        self.model = MistralModel(self.model_args).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Model loaded on {self.device}")

        # Initialize tracking containers for expert usage
        self.expert_usage_stats = defaultdict(list)
        self.token_expert_assignments = []

    def calculate_perplexity(self, texts):
        """
        Calculate perplexity on a list of texts.

        Args:
            texts (list[str]): List of text samples.

        Returns:
            tuple: (perplexity, average_loss)
        """
        total_loss = 0
        total_tokens = 0

        print("Calculating perplexity...")

        with torch.no_grad():
            for text in tqdm(texts):
                # Tokenize input text
                input_ids = self.tokenizer.encode(
                    text, return_tensors='pt', truncation=True, max_length=512
                ).to(self.device)

                if input_ids.size(1) < 2:
                    continue  # Skip too-short sequences

                # Forward pass
                output = self.model(input_ids)
                logits = output[0] if isinstance(output, tuple) else output

                # Shift labels/logits for causal LM
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = input_ids[..., 1:].contiguous()

                # Compute loss over tokens
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction='sum'
                )

                total_loss += loss.item()
                total_tokens += shift_labels.numel()

        # Compute average loss and perplexity
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss))

        return perplexity.item(), avg_loss

    def calculate_bleu_score(self, reference_texts, generated_texts):
        """
        Calculate a simple BLEU score for generated texts.

        Args:
            reference_texts (list[str]): Reference sentences.
            generated_texts (list[str]): Generated sentences.

        Returns:
            float: Average BLEU score.
        """
        try:
            from nltk.translate.bleu_score import sentence_bleu
            from nltk.tokenize import word_tokenize
            import nltk
            nltk.download('punkt', quiet=True)
        except ImportError:
            print("NLTK not installed. Skipping BLEU score.")
            return None

        bleu_scores = []

        for ref, gen in zip(reference_texts, generated_texts):
            ref_tokens = word_tokenize(ref.lower())
            gen_tokens = word_tokenize(gen.lower())

            score = sentence_bleu([ref_tokens], gen_tokens)
            bleu_scores.append(score)

        return np.mean(bleu_scores)

    def track_expert_usage(self, texts, layer_idx=0):
        """
        Track which experts are selected for tokens in a specific MoE layer.

        Args:
            texts (list[str]): Input texts.
            layer_idx (int): Index of transformer layer to analyze.

        Returns:
            tuple: (expert_usage dict, token_assignments list)
        """
        expert_usage = defaultdict(int)
        token_assignments = []

        print(f"Tracking expert usage for layer {layer_idx}...")

        # Hook function to capture expert assignments
        def hook_fn(module, input, output):
            if hasattr(module, 'gate'):
                x_flat = input[0].view(-1, input[0].size(-1))
                gate_logits = module.gate(x_flat)
                _, selected_experts = torch.topk(gate_logits, module.num_experts_per_tok, dim=-1)

                # Save assignments
                for token_experts in selected_experts:
                    token_assignments.append(token_experts.cpu().numpy())
                    for expert_id in token_experts:
                        expert_usage[expert_id.item()] += 1

        # Register hook on MLP MoE module
        hook_handle = self.model.layers[layer_idx].mlp.register_forward_hook(hook_fn)

        with torch.no_grad():
            for text in tqdm(texts[:100]):  # Limit for efficiency
                input_ids = self.tokenizer.encode(
                    text, return_tensors='pt', truncation=True, max_length=256
                ).to(self.device)
                self.model(input_ids)

        # Remove hook
        hook_handle.remove()

        return expert_usage, token_assignments

    def plot_expert_usage(self, expert_usage, save_path='expert_usage.png'):
        """
        Plot expert usage distribution (bar + pie chart).

        Args:
            expert_usage (dict): Mapping expert_id -> count.
            save_path (str): Path to save figure.
        """
        experts = list(expert_usage.keys())
        usage_counts = list(expert_usage.values())

        plt.figure(figsize=(10, 6))

        # Bar plot
        plt.subplot(1, 2, 1)
        bars = plt.bar(experts, usage_counts, color=["#62C177", "#345553"])
        plt.title('Expert Usage Distribution')
        plt.xlabel('Expert ID')
        plt.ylabel('Number of Tokens Processed')
        plt.xticks(experts)

        # Add counts on bars
        for bar, count in zip(bars, usage_counts):
            plt.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(usage_counts)*0.01,
                str(count),
                ha='center', va='bottom'
            )

        # Pie chart
        plt.subplot(1, 2, 2)
        colors = ["#6F54E9", "#B1CD4E"]
        plt.pie(usage_counts, labels=[f'Expert {i}' for i in experts],
                autopct='%1.1f%%', colors=colors)
        plt.title('Expert Load Distribution')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        # Print stats
        total_tokens = sum(usage_counts)
        print(f"\nExpert Usage Statistics:")
        print(f"Total tokens processed: {total_tokens}")
        for expert_id, count in expert_usage.items():
            percentage = (count / total_tokens) * 100
            print(f"Expert {expert_id}: {count} tokens ({percentage:.1f}%)")

    def plot_token_expert_heatmap(self, token_assignments, texts, save_path='token_expert_heatmap.png'):
        """
        Create heatmap showing token-to-expert assignments.

        Args:
            token_assignments (list): List of expert ids per token.
            texts (list): Input text samples.
            save_path (str): Path to save figure.
        """
        # Limit samples
        sample_texts = texts[:5]
        sample_assignments = token_assignments[:sum(len(self.tokenizer.encode(t, truncation=True, max_length=256)) for t in sample_texts)]

        # Build assignment matrix
        max_seq_len = 50
        matrix = np.zeros((len(sample_texts), max_seq_len))

        assignment_idx = 0
        for text_idx, text in enumerate(sample_texts):
            tokens = self.tokenizer.encode(text, truncation=True, max_length=max_seq_len)
            for token_idx in range(len(tokens)):
                if assignment_idx < len(sample_assignments):
                    expert_id = sample_assignments[assignment_idx][0] if len(sample_assignments[assignment_idx]) > 0 else 0
                    matrix[text_idx, token_idx] = expert_id
                    assignment_idx += 1

        # Heatmap
        plt.figure(figsize=(15, 8))
        sns.heatmap(matrix, annot=True, cmap='viridis',
                   xticklabels=[f'Token {i}' for i in range(max_seq_len)],
                   yticklabels=[f'Text {i+1}' for i in range(len(sample_texts))])
        plt.title('Token-Expert Assignment Heatmap')
        plt.xlabel('Token Position')
        plt.ylabel('Text Sample')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def evaluate_model(self):
        """
        Run full evaluation pipeline:
          - Perplexity
          - Expert usage
          - Visualizations
          - Sample generation
          - Save metrics
        """
        print("Starting model evaluation...\n")

        # Load validation data
        print("Loading test dataset...")
        test_dataset = load_dataset("roneneldan/TinyStories", split='validation')
        test_texts = [item['text'] for item in test_dataset.select(range(500))]

        # 1. Perplexity
        print("\n1. Calculating Perplexity...")
        perplexity, avg_loss = self.calculate_perplexity(test_texts[:100])
        print(f"Perplexity: {perplexity:.4f}")
        print(f"Average Loss: {avg_loss:.4f}")

        # 2. Expert usage
        print("\n2. Analyzing Expert Usage...")
        expert_usage, token_assignments = self.track_expert_usage(test_texts[:50])

        # 3. Visualizations
        print("\n3. Creating Visualizations...")
        self.plot_expert_usage(expert_usage)
        self.plot_token_expert_heatmap(token_assignments, test_texts[:5])

        # 4. Sample generations
        print("\n4. Generating Sample Stories...")
        prompts = ["Once upon a time", "The little girl", "In a forest"]
        for prompt in prompts:
            generated = self.generate_text(prompt, max_length=50)
            print(f"Prompt: '{prompt}'")
            print(f"Generated: {generated}\n")

        # 5. Save results
        results = {
            'perplexity': perplexity,
            'average_loss': avg_loss,
            'expert_usage': dict(expert_usage),
            'total_parameters': sum(p.numel() for p in self.model.parameters()),
            'model_config': {
                'dim': self.model_args.dim,
                'n_layers': self.model_args.n_layers,
                'n_heads': self.model_args.n_heads,
                'num_experts': self.model_args.num_experts
            }
        }

        with open('evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=2)

        print("Evaluation complete! Results saved to 'evaluation_results.json'")
        return results

    def generate_text(self, prompt, max_length=50, temperature=0.8):
        """
        Generate text from model given a prompt.

        Args:
            prompt (str): Input prompt.
            max_length (int): Maximum tokens to generate.
            temperature (float): Softmax temperature.

        Returns:
            str: Generated text.
        """
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)

        with torch.no_grad():
            for _ in range(max_length):
                output = self.model(input_ids)
                logits = output[0] if isinstance(output, tuple) else output

                # Sample next token
                next_token_logits = logits[0, -1, :] / temperature
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, 1)

                # Append token
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

        return self.tokenizer.decode(input_ids[0], skip_special_tokens=True)


def main():
    """Entry point for running evaluation."""
    print("=" * 60)
    print("MODEL EVALUATION AND MoE ANALYSIS")
    print("=" * 60)

    # Initialize evaluator with trained checkpoint
    evaluator = ModelEvaluator('trained_model.pt')

    # Run evaluation
    results = evaluator.evaluate_model()

    # Final summary
    print(f"\nFinal Results Summary:")
    print(f"Perplexity: {results['perplexity']:.4f}")
    print(f"Parameters: {results['total_parameters']:,}")
    print(f"Expert Usage: {results['expert_usage']}")


if __name__ == "__main__":
    # Check visualization dependencies
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("Please install visualization libraries:")
        print("pip install matplotlib seaborn")
        exit(1)

    main()
