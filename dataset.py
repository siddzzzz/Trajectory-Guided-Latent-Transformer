import os
import urllib.request
import torch
from torch.utils.data import Dataset

# URLs for datasets
DATASETS = {
    "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "wikitext2": "https://raw.githubusercontent.com/pytorch/examples/master/word_language_model/data/wikitext-2/train.txt"
}

class CharTokenizer:
    """Fallback tokenizer in case transformers library is not installed."""
    def __init__(self, text: str):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join([self.itos[i] for i in ids])

class GPT2TokenizerWrapper:
    """Wrapper around HuggingFace GPT2 tokenizer to present uniform API."""
    def __init__(self):
        from transformers import GPT2Tokenizer
        # Load local or download
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.vocab_size = self.tokenizer.vocab_size

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

class TextDataset(Dataset):
    def __init__(self, token_ids: list[int], max_seq_len: int = 256, is_train: bool = False):
        self.token_ids = token_ids
        self.max_seq_len = max_seq_len
        self.is_train = is_train
        # Keep the exact same epoch length (number of batches) as before for a fair comparison
        self.num_chunks = len(token_ids) // max_seq_len

    def __len__(self):
        # Drop the last fractional chunk if it's too short to form a full sequence
        return max(0, self.num_chunks - 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_train:
            # Overlapping chunks: pick a completely random starting index to prevent memorization
            # Upper bound ensures we have room for max_seq_len + 1 tokens
            high = max(1, len(self.token_ids) - self.max_seq_len - 1)
            start_idx = torch.randint(0, high, (1,)).item()
        else:
            # Non-overlapping chunks: deterministic stepping for fair validation
            start_idx = idx * self.max_seq_len
            
        chunk = self.token_ids[start_idx : start_idx + self.max_seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

def get_dataset_and_tokenizer(dataset_name: str = "shakespeare", max_seq_len: int = 256, val_split: float = 0.1, force_char_tokenizer: bool = False):
    """
    Downloads raw dataset if not present, tokenizes, and returns train/val PyTorch datasets and tokenizer.
    """
    os.makedirs("data", exist_ok=True)
    filepath = os.path.join("data", f"{dataset_name}.txt")
    
    if not os.path.exists(filepath):
        url = DATASETS.get(dataset_name, DATASETS["shakespeare"])
        print(f"Downloading dataset from {url} to {filepath}...")
        urllib.request.urlretrieve(url, filepath)
        print("Download complete.")
        
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
        
    if force_char_tokenizer:
        # Truncate text for quick testing to keep memory usage extremely low in sandboxed environments
        text = text[:2000]
        
    # Attempt to load GPT-2 tokenizer, fallback to CharTokenizer
    try:
        if force_char_tokenizer:
            raise ImportError("Forced character tokenizer requested")
        print("Attempting to load GPT-2 Tokenizer...")
        tokenizer = GPT2TokenizerWrapper()
        print("Using GPT-2 Subword Tokenizer.")
    except ImportError:
        print("Using Character-Level Tokenizer.")
        tokenizer = CharTokenizer(text)
        print(f"Vocab size: {tokenizer.vocab_size}.")
        
    print("Tokenizing entire dataset (this may take a few moments)...")
    token_ids = tokenizer.encode(text)
    print(f"Dataset tokenization complete. Total tokens: {len(token_ids)}")
    
    # Train/Val split with guard for short datasets
    n = len(token_ids)
    val_size = int(n * val_split)
    
    if val_size <= max_seq_len + 1:
        # For short datasets (like quick test), use the full data for both splits
        train_ids = token_ids
        val_ids = token_ids
    else:
        train_ids = token_ids[:-val_size]
        val_ids = token_ids[-val_size:]
    
    train_dataset = TextDataset(train_ids, max_seq_len, is_train=True)
    val_dataset = TextDataset(val_ids, max_seq_len, is_train=False)
    
    return train_dataset, val_dataset, tokenizer
