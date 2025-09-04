from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset


class TinyStoriesDataset(Dataset):
    """
    Custom PyTorch Dataset for loading and tokenizing TinyStories dataset.
    Each sample returns input_ids and labels for causal language modeling.
    """

    def __init__(self, tokenizer, max_length=512):
        
        # Load TinyStories dataset
        print("Loading TinyStories dataset...")
        dataset = load_dataset("roneneldan/TinyStories", split="train")

        # TAke a subset (1000000) for fast 
        self.dataset = dataset.select(range(10000))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        """Return number of samples in the dataset"""
        return len(self.dataset)
    
    def __getitem__(self, idx):
        
        text = self.dataset[idx]["text"]
        tokens = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = tokens['input_ids'].squeeze()

        return {
            'input_ids': input_ids,
            'labels': input_ids.clone()
        }