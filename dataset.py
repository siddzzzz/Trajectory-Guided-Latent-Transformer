import math
import os
from typing import Optional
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

def get_dataset_and_tokenizer(
    dataset_name: str = "shakespeare",
    max_seq_len: int = 256,
    val_split: float = 0.05,
    test_split: float = 0.05,
    force_char_tokenizer: bool = False,
    return_test: bool = False,
    max_tokens: Optional[int] = None,
):
    """
    Downloads raw dataset if not present, tokenizes, and returns train/val[/test] PyTorch datasets and tokenizer.

    Split hygiene:
      - OpenWebText (`openwebtext-10`): Shards train-00000..train-00009 with explicit <|endoftext|> (50256)
        document delimiters, partitioned contiguously into 90% train / 5% val / 5% test.
      - WikiText-103 (`wikitext103`): Uses official HuggingFace `train`, `validation`, and `test` splits
        so hyperparameter selection uses validation and final ablations evaluate held-out test.
    """
    if dataset_name == "openwebtext-10":
        try:
            import numpy as np
            from datasets import load_dataset
            
            os.makedirs("data", exist_ok=True)
            tag = f"_{max_tokens // 1_000_000}m" if (max_tokens is not None and max_tokens > 0) else ""
            bin_path = os.path.join("data", f"openwebtext-10{tag}.bin")
            full_bin_path = os.path.join("data", "openwebtext-10.bin")
            
            print("Attempting to load GPT-2 Tokenizer...")
            tokenizer = GPT2TokenizerWrapper()
            eos_id = getattr(tokenizer.tokenizer, "eos_token_id", 50256) or 50256
            
            if os.path.exists(bin_path):
                print(f"Loading cached tokenized OpenWebText from {bin_path}...")
                token_ids = np.memmap(bin_path, dtype=np.uint16, mode='r')
                print(f"Loaded {len(token_ids):,} tokens successfully from cache.")
            elif os.path.exists(full_bin_path) and os.path.getsize(full_bin_path) > 1000:
                print(f"Loading cached full OpenWebText from {full_bin_path}...")
                token_ids = np.memmap(full_bin_path, dtype=np.uint16, mode='r')
                if max_tokens is not None and len(token_ids) > max_tokens:
                    token_ids = token_ids[:max_tokens]
                print(f"Using {len(token_ids):,} tokens from cached binary.")
            else:
                num_shards = 10
                if max_tokens is not None and max_tokens > 0:
                    num_shards = min(10, max(1, math.ceil(max_tokens / 110_000_000)))
                print(f"Loading {num_shards} shard(s) of OpenWebText (train-00000..train-{num_shards-1:05d}) via HuggingFace Parquet...")
                data_files = [f"hf://datasets/Skylion007/openwebtext/plain_text/train-{i:05d}-of-00080.parquet" for i in range(num_shards)]
                hf_dataset = load_dataset("parquet", data_files=data_files, split="train")
                
                print("Tokenizing OpenWebText with explicit <|endoftext|> document delimiters...")
                try:
                    num_proc = min(4, os.cpu_count() or 1)
                except Exception:
                    num_proc = 1
                
                def tokenize_function(examples):
                    batch_outputs = tokenizer.tokenizer(examples["text"], truncation=False, add_special_tokens=False)
                    delimited = [ids + [eos_id] for ids in batch_outputs["input_ids"]]
                    return {"input_ids": delimited}
                
                tokenized_dataset = hf_dataset.map(
                    tokenize_function,
                    batched=True,
                    batch_size=1000,
                    remove_columns=["text"],
                    num_proc=num_proc,
                    desc="Tokenizing OpenWebText batches"
                )
                
                print("Writing tokenized IDs to binary cache file (Zero-RAM stream)...")
                written = 0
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
                            if max_tokens is not None and written + len(write_buffer) >= max_tokens:
                                take = max_tokens - written
                                arr = np.array(write_buffer[:take], dtype=np.uint16)
                                f.write(arr.tobytes())
                                written += len(arr)
                                write_buffer = []
                                break
                            arr = np.array(write_buffer, dtype=np.uint16)
                            f.write(arr.tobytes())
                            written += len(arr)
                            write_buffer = []
                            
                    if write_buffer and (max_tokens is None or written < max_tokens):
                        if max_tokens is not None:
                            write_buffer = write_buffer[: max_tokens - written]
                        arr = np.array(write_buffer, dtype=np.uint16)
                        f.write(arr.tobytes())
                
                token_ids = np.memmap(bin_path, dtype=np.uint16, mode='r')
                print(f"\nDataset tokenization complete. Total tokens: {len(token_ids):,}")
            
            if max_tokens is not None and len(token_ids) > max_tokens:
                token_ids = token_ids[:max_tokens]
            n = len(token_ids)
            val_size = int(n * val_split)
            test_size = int(n * test_split)
            
            train_ids = token_ids[: n - val_size - test_size]
            val_ids = token_ids[n - val_size - test_size : n - test_size]
            test_ids = token_ids[n - test_size :]
            
            train_dataset = TextDataset(train_ids, max_seq_len, is_train=True)
            val_dataset = TextDataset(val_ids, max_seq_len, is_train=False)
            if return_test:
                test_dataset = TextDataset(test_ids, max_seq_len, is_train=False)
                return train_dataset, val_dataset, test_dataset, tokenizer
            return train_dataset, val_dataset, tokenizer
            
        except ImportError as e:
            raise ImportError(f"Please install 'datasets' and 'tqdm' libraries to load OpenWebText: {e}")

    os.makedirs("data", exist_ok=True)
    if dataset_name == "wikitext103":
        try:
            import numpy as np
            wt_train_bin = os.path.join("data", "wikitext103_train.bin")
            wt_val_bin = os.path.join("data", "wikitext103_val.bin")
            wt_test_bin = os.path.join("data", "wikitext103_test.bin")
            tokenizer = GPT2TokenizerWrapper()
            if os.path.exists(wt_train_bin) and os.path.exists(wt_val_bin) and os.path.exists(wt_test_bin):
                train_ids = np.memmap(wt_train_bin, dtype=np.uint16, mode="r")
                if max_tokens is not None and len(train_ids) > max_tokens:
                    train_ids = train_ids[:max_tokens]
                val_ids = np.memmap(wt_val_bin, dtype=np.uint16, mode="r")
                test_ids = np.memmap(wt_test_bin, dtype=np.uint16, mode="r")
                train_dataset = TextDataset(train_ids, max_seq_len, is_train=True)
                val_dataset = TextDataset(val_ids, max_seq_len, is_train=False)
                if return_test:
                    return train_dataset, val_dataset, TextDataset(test_ids, max_seq_len, is_train=False), tokenizer
                return train_dataset, val_dataset, tokenizer
            try:
                from datasets import load_dataset
                print("Loading official WikiText-103 train/validation/test splits via HuggingFace...")
                for split_name, out_bin in [("train", wt_train_bin), ("validation", wt_val_bin), ("test", wt_test_bin)]:
                    ds_split = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split_name)
                    ids = []
                    for line in ds_split["text"]:
                        if line:
                            ids.extend(tokenizer.encode(line + "\n"))
                    np.array(ids, dtype=np.uint16).tofile(out_bin)
                train_ids = np.memmap(wt_train_bin, dtype=np.uint16, mode="r")
                if max_tokens is not None and len(train_ids) > max_tokens:
                    train_ids = train_ids[:max_tokens]
                val_ids = np.memmap(wt_val_bin, dtype=np.uint16, mode="r")
                test_ids = np.memmap(wt_test_bin, dtype=np.uint16, mode="r")
                train_dataset = TextDataset(train_ids, max_seq_len, is_train=True)
                val_dataset = TextDataset(val_ids, max_seq_len, is_train=False)
                if return_test:
                    return train_dataset, val_dataset, TextDataset(test_ids, max_seq_len, is_train=False), tokenizer
                return train_dataset, val_dataset, tokenizer
            except Exception as e:
                print(f"[Info] Falling back to local wikitext103 text split due to: {e}")
        except ImportError:
            pass

    filepath = os.path.join("data", f"{dataset_name}.txt")
    
    if not os.path.exists(filepath):
        if dataset_name == "wikitext103":
            try:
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
        text = text[:20000]
        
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
    
    try:
        from tqdm import tqdm
        total_lines = text.count('\n') + 1
        line_iterator = tqdm(io.StringIO(text), total=total_lines, desc=f"Tokenizing {dataset_name}")
    except ImportError:
        line_iterator = io.StringIO(text)
        
    for line in line_iterator:
        if line:
            token_ids.extend(tokenizer.encode(line))
            
    print(f"\nDataset tokenization complete. Total tokens: {len(token_ids)}")
    
    # Train/Val/Test split with guard for short datasets
    n = len(token_ids)
    val_size = int(n * val_split)
    test_size = int(n * test_split)
    
    if val_size <= max_seq_len + 1 or test_size <= max_seq_len + 1:
        train_ids = token_ids
        val_ids = token_ids
        test_ids = token_ids
    else:
        train_ids = token_ids[: n - val_size - test_size]
        val_ids = token_ids[n - val_size - test_size : n - test_size]
        test_ids = token_ids[n - test_size :]
    
    train_dataset = TextDataset(train_ids, max_seq_len, is_train=True)
    val_dataset = TextDataset(val_ids, max_seq_len, is_train=False)
    if return_test:
        test_dataset = TextDataset(test_ids, max_seq_len, is_train=False)
        return train_dataset, val_dataset, test_dataset, tokenizer
    return train_dataset, val_dataset, tokenizer
