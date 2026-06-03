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
        try:
            from transformers import GPT2TokenizerFast as TokenizerClass
        except ImportError:
            from transformers import GPT2Tokenizer as TokenizerClass
        # Load local or download
        self.tokenizer = TokenizerClass.from_pretrained("gpt2")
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
    if dataset_name == "openwebtext-10":
        try:
            import numpy as np
            # pyrefly: ignore [missing-import]
            from datasets import load_dataset
            
            os.makedirs("data", exist_ok=True)
            bin_path = os.path.join("data", "openwebtext-10.bin")
            
            print("Attempting to load GPT-2 Tokenizer...")
            tokenizer = GPT2TokenizerWrapper()
            
            if os.path.exists(bin_path):
                print(f"Loading cached tokenized OpenWebText from {bin_path}...")
                token_ids = np.memmap(bin_path, dtype=np.uint16, mode='r')
                print(f"Loaded {len(token_ids):,} tokens successfully from cache.")
            else:
                print("Loading 10 Shards of OpenWebText (5GB, ~1.1B tokens) via HuggingFace Parquet...")
                # We explicitly load only 10 shards to perfectly match Aikosh's 5GB storage limit
                # Loading as "parquet" directly bypasses any metadata size mismatch errors
                data_files = [f"hf://datasets/Skylion007/openwebtext/plain_text/train-{i:05d}-of-00080.parquet" for i in range(10)]
                hf_dataset = load_dataset("parquet", data_files=data_files, split="train")
                
                print("Tokenizing OpenWebText with fast HuggingFace dataset mapping...")
                
                # Determine number of processes for tokenization
                try:
                    num_proc = min(4, os.cpu_count() or 1)
                except Exception:
                    num_proc = 1
                
                def tokenize_function(examples):
                    batch_outputs = tokenizer.tokenizer(examples["text"], truncation=False, add_special_tokens=False)
                    return {"input_ids": batch_outputs["input_ids"]}
                
                tokenized_dataset = hf_dataset.map(
                    tokenize_function,
                    batched=True,
                    batch_size=1000,
                    remove_columns=["text"],
                    num_proc=num_proc,
                    desc="Tokenizing OpenWebText batches"
                )
                
                print("Writing tokenized IDs to binary cache file (Zero-RAM stream)...")
                with open(bin_path, "wb") as f:
                    try:
                        from tqdm import tqdm
                        batch_iterator = tqdm(tokenized_dataset, desc="Writing to binary file")
                    except ImportError:
                        batch_iterator = tokenized_dataset
                        
                    write_buffer = []
                    buffer_limit = 1000000  # Write every 1M tokens to disk
                    
                    for item in batch_iterator:
                        write_buffer.extend(item["input_ids"])
                        if len(write_buffer) >= buffer_limit:
                            arr = np.array(write_buffer, dtype=np.uint16)
                            f.write(arr.tobytes())
                            write_buffer = []
                            
                    if write_buffer:
                        arr = np.array(write_buffer, dtype=np.uint16)
                        f.write(arr.tobytes())
                
                token_ids = np.memmap(bin_path, dtype=np.uint16, mode='r')
                print(f"\nDataset tokenization complete. Total tokens: {len(token_ids):,}")
            
            n = len(token_ids)
            val_size = int(n * val_split)
            
            train_ids = token_ids[:-val_size]
            val_ids = token_ids[-val_size:]
            
            train_dataset = TextDataset(train_ids, max_seq_len, is_train=True)
            val_dataset = TextDataset(val_ids, max_seq_len, is_train=False)
            
            return train_dataset, val_dataset, tokenizer
            
        except ImportError as e:
            raise ImportError(f"Please install 'datasets' and 'tqdm' libraries to load OpenWebText: {e}")

    os.makedirs("data", exist_ok=True)
    filepath = os.path.join("data", f"{dataset_name}.txt")
    
    if not os.path.exists(filepath):
        if dataset_name == "wikitext103":
            try:
                # pyrefly: ignore [missing-import]
                from datasets import load_dataset
                print("Downloading wikitext-103 via HuggingFace datasets...")
                hf_dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
                text = "\n".join(hf_dataset["text"])
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(text)
                print("Download and text extraction complete.")
            except ImportError:
                raise ImportError("Please install 'datasets' library to download wikitext103 (pip install datasets)")
        else:
            url = DATASETS.get(dataset_name)
            if not url:
                raise ValueError(f"Unknown dataset: {dataset_name}")
                
            print(f"Downloading dataset from {url}...")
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
        
    print("Tokenizing entire dataset in chunks to prevent memory spikes...")
    import io
    token_ids = []
    
    # Add a progress bar so we can see it working
    try:
        from tqdm import tqdm
        total_lines = text.count('\n') + 1
        line_iterator = tqdm(io.StringIO(text), total=total_lines, desc="Tokenizing WikiText-103")
    except ImportError:
        line_iterator = io.StringIO(text)
        
    # io.StringIO yields lines without duplicating the massive string in memory
    for line in line_iterator:
        if line:
            token_ids.extend(tokenizer.encode(line))
            
    print(f"\nDataset tokenization complete. Total tokens: {len(token_ids)}")
    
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
