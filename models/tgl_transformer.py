import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy

class TGLAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        
        self.W_KG = nn.Linear(d_model, d_model, bias=False)
        self.W_VG = nn.Linear(d_model, d_model, bias=False)
        
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
        # Standard causal mask for local keys: (1, 1, max_seq_len, max_seq_len)
        self.register_buffer("bias", torch.tril(torch.ones(max_seq_len, max_seq_len))
                                     .view(1, 1, max_seq_len, max_seq_len))

    def forward(self, x: torch.Tensor, g_seq: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, d_model) - Local hidden states
        g_seq: (B, N, d_model) - Waypoint vector for each token position
        """
        B, N, C = x.shape
        
        # 1. Local projections (B, num_heads, N, d_k)
        q = self.W_Q(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        k = self.W_K(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        v = self.W_V(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        
        # 2. Waypoint projections (B, num_heads, N, d_k)
        k_g = self.W_KG(g_seq).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        v_g = self.W_VG(g_seq).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        
        # 3. Local attention scores: (B, num_heads, N, N)
        scores_local = torch.matmul(q, k.transpose(-2, -1))
        
        # 4. Trajectory attention scores: (B, num_heads, N, 1)
        # Dot product of q_t and k_g_t for each token t
        scores_traj = torch.sum(q * k_g, dim=-1, keepdim=True)
        
        # Mask out trajectory scores for prompt tokens (where g_seq is zero)
        is_prompt = (g_seq.abs().sum(dim=-1, keepdim=True) == 0).unsqueeze(1) # (B, 1, N, 1)
        scores_traj = scores_traj.masked_fill(is_prompt, float('-inf'))
        
        # 5. Concatenate trajectory score as prefix index 0: (B, num_heads, N, N+1)
        scores = torch.cat([scores_traj, scores_local], dim=-1)
        scores = scores / math.sqrt(self.d_k)
        
        # 6. Apply causal mask (first column is global prefix waypoint - always visible)
        prefix_mask = torch.zeros((1, 1, N, 1), device=x.device)
        causal_mask = self.bias[:, :, :N, :N] == 0
        causal_mask_full = torch.cat([prefix_mask, causal_mask], dim=-1)
        
        scores = scores.masked_fill(causal_mask_full == 1, float('-inf'))
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # 7. Value aggregation
        # Index 0 is waypoint (attn_weights[:, :, :, :1]), indices 1:N+1 are local values
        out_local = torch.matmul(attn_weights[:, :, :, 1:], v)
        out_traj = attn_weights[:, :, :, :1] * v_g
        out = out_local + out_traj
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(B, N, self.d_model)
        return self.proj_dropout(self.out_proj(out))

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_2(self.act(self.w_1(x))))

class TGLDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.attn = TGLAttention(d_model, num_heads, max_seq_len, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, g_seq: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), g_seq)
        x = x + self.ff(self.ln_2(x))
        return x

class LatentPlanner(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, num_layers: int, K: int, dropout: float = 0.1):
        super().__init__()
        self.K = K
        
        # Non-causal encoder for prompt sequence
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff, 
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Causal decoder for waypoints
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff, 
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Learnable initial sequence queries for waypoints
        self.Q_traj = nn.Parameter(torch.randn(K, d_model) * 0.02)
        
        # Causal mask for planning steps
        self.register_buffer("causal_mask", torch.triu(torch.full((K, K), float('-inf')), diagonal=1))

    def forward(self, x_prompt_embed: torch.Tensor) -> torch.Tensor:
        """
        x_prompt_embed: (B, N_prompt, d_model) - Embeddings of the prompt tokens
        Returns:
            G: (B, K, d_model) - Ordered waypoints
        """
        B = x_prompt_embed.size(0)
        
        # Encode the prompt bidirectionally
        memory = self.encoder(x_prompt_embed)
        
        # Expand traj queries for batch size
        tgt = self.Q_traj.unsqueeze(0).expand(B, -1, -1) # (B, K, d_model)
        
        # Decode the K waypoints causally
        G = self.decoder(tgt=tgt, memory=memory, tgt_mask=self.causal_mask)
        return G

class GeneratorDecoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int, 
                 num_layers: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        
        self.layers = nn.ModuleList([
            TGLDecoderBlock(d_model, num_heads, d_ff, max_seq_len, dropout)
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.boundary_head = nn.Linear(d_model, 1) # Boundary prediction prob
        
        # Weight tie embeddings
        self.token_embed.weight = self.lm_head.weight

    def forward(self, idx: torch.Tensor, g_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = idx.device
        b, t = idx.size()
        
        # Positional encodings
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
        x = self.token_embed(idx) + self.pos_embed(pos)
        x = self.embed_dropout(x)
        
        # Process decoder blocks
        for layer in self.layers:
            x = layer(x, g_seq)
            
        x_norm = self.ln_f(x)
        logits = self.lm_head(x_norm)
        boundary_logits = self.boundary_head(x_norm).squeeze(-1) # (B, t)
        
        return logits, boundary_logits, x_norm

class TGLTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int, 
                 num_layers: int, max_seq_len: int, K: int, dropout: float = 0.1):
        super().__init__()
        self.K = K
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # 1. Trajectory Planner
        self.planner = LatentPlanner(d_model, num_heads, d_ff, num_layers=3, K=K, dropout=dropout)
        
        # 2. Generator Decoder
        self.generator = GeneratorDecoder(vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len, dropout)
        
        # 3. EMA Generator Decoder for forecasting stability
        self.generator_ema = copy.deepcopy(self.generator)
        for param in self.generator_ema.parameters():
            param.requires_grad = False
            
        self.apply(self._init_weights)
        
        # Apply special scaled initialization to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('out_proj.weight') or pn.endswith('w_2.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * num_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def update_ema(self, decay=0.999):
        for p, p_ema in zip(self.generator.parameters(), self.generator_ema.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1 - decay)

    def forward(self, idx: torch.Tensor, prompt_len: int, targets: torch.Tensor = None):
        """
        idx: (B, N) - Token indices (prompt + response)
        prompt_len: The length of the prompt prefix
        targets: (B, N) - Standard LM targets
        """
        B, N = idx.shape
        device = idx.device
        
        # 1. Run the Planner on prompt tokens only
        prompt_embeds = self.generator.token_embed(idx[:, :prompt_len])
        # Add positional embeddings to planner
        pos_prompt = torch.arange(0, prompt_len, dtype=torch.long, device=device).unsqueeze(0)
        prompt_embeds = prompt_embeds + self.generator.pos_embed(pos_prompt)
        
        # G: (B, K, d_model)
        G = self.planner(prompt_embeds)
        
        # 2. Build the training waypoint sequence (g_seq) and boundary targets
        L_r = N - prompt_len
        C = math.ceil(L_r / self.K)
        
        g_seq = torch.zeros(B, N, self.d_model, device=device)
        boundary_targets = torch.full((B, N), -1.0, device=device) # -1.0 means ignore
        
        for t in range(prompt_len, N):
            t_resp = t - prompt_len
            k = min(t_resp // C, self.K - 1)
            g_seq[:, t, :] = G[:, k, :]
            
            # Boundary calculation
            is_boundary = (t_resp == (k + 1) * C - 1) and (k < self.K - 1)
            boundary_targets[:, t] = 1.0 if is_boundary else 0.0
            
        # 3. Forward pass through Generator
        logits, boundary_logits, hidden_states = self.generator(idx, g_seq)
        
        # 4. Generate target representations using EMA target network (for contrastive loss)
        with torch.no_grad():
            _, _, hidden_states_target = self.generator_ema(idx, g_seq)
            
        # 5. Extract chunk-level average representations from EMA hidden states
        h_chunk_targets = torch.zeros(B, self.K, self.d_model, device=device)
        for k in range(self.K):
            chunk_start = prompt_len + k * C
            chunk_end = min(prompt_len + (k + 1) * C, N)
            if chunk_start < chunk_end:
                h_chunk_targets[:, k, :] = hidden_states_target[:, chunk_start:chunk_end, :].mean(dim=1)
                
        # 6. Compute loss components if targets are provided
        loss_text = None
        loss_forecasting = None
        loss_boundary = None
        loss = None
        
        if targets is not None:
            # A. Text generation loss (only on the response tokens)
            loss_text = F.cross_entropy(
                logits[:, prompt_len-1:, :].reshape(-1, logits.size(-1)), 
                targets[:, prompt_len-1:].reshape(-1), 
                ignore_index=-1
            )
            
            # B. BCE Boundary loss
            # Only compute loss on active response tokens
            mask = boundary_targets != -1.0
            loss_boundary = F.binary_cross_entropy_with_logits(
                boundary_logits[mask], boundary_targets[mask]
            )
            
            # C. InfoNCE forecasting loss (across both batch and sequence dimensions)
            temp = 0.07
            g_all = F.normalize(G.reshape(B * self.K, -1), p=2, dim=-1)
            h_all = F.normalize(h_chunk_targets.reshape(B * self.K, -1), p=2, dim=-1)
            
            # Similarity matrix (B*K, B*K)
            sim_matrix = torch.matmul(g_all, h_all.T) / temp
            lbls = torch.arange(B * self.K, device=device)
            loss_forecasting = F.cross_entropy(sim_matrix, lbls)
            
        return logits, G, boundary_logits, loss_text, loss_forecasting, loss_boundary
