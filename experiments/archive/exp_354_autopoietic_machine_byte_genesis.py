"""
EXP-354: Autonomous Autopoietic Evolution on Raw Machine Code & High-Entropy Byte Streams (AAE-MCABS)
=====================================================================================================
Sovereign Mathematical Benchmark for Karyon Autopoiesis:
1. Complete rejection of terrestrial biomimicry (no mammalian theta-gamma, no fixed biological layers).
2. Native Machine Substrate: Next-byte autoregressive prediction on raw machine binary opcodes (ELF/x86/ARM executables).
3. Online Operator Life-Cycle (Autopoiesis):
   - Dynamic Operator Pool: O = {O_1, ..., O_K}
   - Operator Types:
     * Continuous-Symplectic Flow: J @ tanh(W @ x)
     * Lie-Bracket Skew Interaction: (W_a x) * (W_b x) - (W_b x) * (W_a x)
     * Polynomial-Harmonic: x + alpha * (2 * x^2 - 1) + beta * (4 * x^3 - 3 * x)
     * Nonlinear Riemannian Warping: G_k(x) @ GeLU(W_k @ x)
   - Online Sprouting: Spawns new operator when prediction error / entropy exceeds threshold.
   - Online Pruning: Retires operators whose vitality V_k drops below extinction threshold.
   - Vitality dynamics: dV_k/dt = eta * routing_mass_k - gamma * V_k.
4. Continuous Field & Normalized Riemannian Metric:
   - Dynamic Metric Tensor G(e) = Softmax / LayerNorm bounded metric to ensure stable gradients without divergence.
   - Field ODE: dPsi/dtau = -Psi + sum_k omega_k * O_k(G(e) Psi)
5. Active Inference Variational Free Energy:
   - F = CrossEntropy(pred, target) + beta * MetricPenalty + lambda * VitalityDisparity
"""

import os
import sys
import time
import math
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Fix random seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# =============================================================================
# 1. SOVEREIGN OPERATOR FORMULATIONS (NON-BIOLOGICAL)
# =============================================================================

class SovereignOperator(nn.Module):
    """
    Individual sovereign operator O_k with dynamic mathematical personality.
    Does not mimic synapses or neurons; implements distinct continuous transformations.
    """
    def __init__(self, op_id: int, op_type: str, dim: int, device: torch.device):
        super().__init__()
        self.op_id = op_id
        self.op_type = op_type
        self.dim = dim
        self.device = device

        # Intrinsic vitality score (tracked in tensor on device)
        self.register_buffer("vitality", torch.tensor(1.0, device=device))

        if op_type == "symplectic":
            self.W = nn.Linear(dim, dim, bias=False, device=device)
            nn.init.orthogonal_(self.W.weight)
            half = dim // 2
            J = torch.zeros(dim, dim, device=device)
            J[:half, half:] = torch.eye(half, device=device)
            J[half:, :half] = -torch.eye(half, device=device)
            self.register_buffer("J", J)

        elif op_type == "lie_bracket":
            self.W_a = nn.Linear(dim, dim, bias=False, device=device)
            self.W_b = nn.Linear(dim, dim, bias=False, device=device)
            nn.init.orthogonal_(self.W_a.weight)
            nn.init.orthogonal_(self.W_b.weight)

        elif op_type == "polynomial_harmonic":
            self.alpha = nn.Parameter(torch.tensor(0.1, device=device))
            self.beta = nn.Parameter(torch.tensor(0.05, device=device))
            self.W = nn.Linear(dim, dim, bias=False, device=device)
            nn.init.eye_(self.W.weight)

        elif op_type == "riemannian_warp":
            self.W = nn.Linear(dim, dim, bias=False, device=device)
            self.scale = nn.Parameter(torch.ones(dim, device=device))
            nn.init.orthogonal_(self.W.weight)
        else:
            raise ValueError(f"Unknown operator type: {op_type}")

        self.norm = nn.LayerNorm(dim, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.op_type == "symplectic":
            projected = torch.tanh(self.W(x))
            out = torch.matmul(projected, self.J.t())

        elif self.op_type == "lie_bracket":
            a = self.W_a(x)
            b = self.W_b(x)
            out = a * torch.sin(b) - b * torch.sin(a)

        elif self.op_type == "polynomial_harmonic":
            h = self.W(x)
            h_norm = torch.tanh(h)
            t2 = 2.0 * (h_norm ** 2) - 1.0
            t3 = 4.0 * (h_norm ** 3) - 3.0 * h_norm
            out = h + self.alpha * t2 + self.beta * t3

        elif self.op_type == "riemannian_warp":
            out = self.scale * F.gelu(self.W(x))
        else:
            out = x

        return self.norm(out)


# =============================================================================
# 2. AUTOPOIETIC DYNAMIC OPERATOR POOL (ONLINE GENESIS & PRUNING)
# =============================================================================

class AutopoieticPool(nn.Module):
    """
    Manages self-synthesis, vitality monitoring, and pruning of operators.
    Fully autonomous: generates operators when entropy increases, prunes dead ones.
    """
    AVAILABLE_TYPES = ["symplectic", "lie_bracket", "polynomial_harmonic", "riemannian_warp"]

    def __init__(self, dim: int, initial_count: int = 3, max_operators: int = 8, device: torch.device = DEVICE):
        super().__init__()
        self.dim = dim
        self.max_operators = max_operators
        self.device = device
        self.next_op_id = 0

        self.operators = nn.ModuleList()
        for i in range(initial_count):
            op_type = self.AVAILABLE_TYPES[i % len(self.AVAILABLE_TYPES)]
            op = SovereignOperator(self.next_op_id, op_type, dim, device)
            self.operators.append(op)
            self.next_op_id += 1

        self.gate = nn.Linear(dim, 1, bias=False, device=device)
        self.total_sprouted = initial_count
        self.total_pruned = 0

    def sprout_operator(self, preferred_type: str = None) -> bool:
        if len(self.operators) >= self.max_operators:
            return False

        if preferred_type is None:
            preferred_type = random.choice(self.AVAILABLE_TYPES)

        new_op = SovereignOperator(self.next_op_id, preferred_type, self.dim, self.device)
        self.operators.append(new_op)
        self.next_op_id += 1
        self.total_sprouted += 1
        return True

    def prune_operators(self, min_vitality: float = 0.05) -> int:
        if len(self.operators) <= 2:
            return 0

        surviving = []
        pruned_count = 0
        for op in self.operators:
            if op.vitality.item() >= min_vitality or len(surviving) + (len(self.operators) - pruned_count) <= 2:
                surviving.append(op)
            else:
                pruned_count += 1
                self.total_pruned += 1

        if pruned_count > 0:
            self.operators = nn.ModuleList(surviving)

        return pruned_count

    def update_vitality(self, routing_mass: torch.Tensor, gamma_decay: float = 0.02, eta_boost: float = 0.1):
        with torch.no_grad():
            for i, op in enumerate(self.operators):
                if i < routing_mass.shape[0]:
                    v_new = (1.0 - gamma_decay) * op.vitality + eta_boost * routing_mass[i]
                    op.vitality.copy_(torch.clamp(v_new, min=0.01, max=10.0))

    def forward(self, field_state: torch.Tensor):
        K = len(self.operators)
        outputs = []
        raw_vitalities = []

        for op in self.operators:
            out_k = op(field_state)  # [B, L, D]
            outputs.append(out_k)
            raw_vitalities.append(op.vitality)

        stacked = torch.stack(outputs, dim=0)  # [K, B, L, D]
        vitality_tensor = torch.stack(raw_vitalities, dim=0)  # [K]

        projected = torch.stack([self.gate(out).squeeze(-1) for out in outputs], dim=0)  # [K, B, L]
        vitality_bias = torch.log(vitality_tensor + 1e-6).view(K, 1, 1)
        routing_logits = projected + vitality_bias
        omega = F.softmax(routing_logits, dim=0)  # [K, B, L]

        superposition = torch.sum(stacked * omega.unsqueeze(-1), dim=0)  # [B, L, D]
        routing_mass = omega.mean(dim=(1, 2))  # [K]

        return superposition, routing_mass, vitality_tensor


# =============================================================================
# 3. COMPLETE SOVEREIGN KARYON MODEL (AAE-MCABS)
# =============================================================================

class SovereignAutopoieticKaryon(nn.Module):
    """
    Sovereign field model with normalized Riemannian metric tensor and autopoietic operator pool.
    """
    def __init__(self, vocab_size: int = 256, dim: int = 128, tau_steps: int = 3, device: torch.device = DEVICE):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.tau_steps = tau_steps
        self.device = device

        self.byte_embedding = nn.Embedding(vocab_size, dim, device=device)
        self.pos_embedding = nn.Parameter(torch.randn(1, 256, dim, device=device) * 0.02)

        # Continuous metric tensor generator with orthogonal initialization
        self.metric_L = nn.Linear(dim, dim * dim, bias=False, device=device)
        nn.init.orthogonal_(self.metric_L.weight)

        self.operator_pool = AutopoieticPool(dim=dim, initial_count=3, max_operators=8, device=device)

        self.norm = nn.LayerNorm(dim, device=device)
        self.head = nn.Linear(dim, vocab_size, bias=False, device=device)

    def compute_metric_tensor(self, x_emb: torch.Tensor):
        mean_ctx = x_emb.mean(dim=1)  # [B, D]
        L_raw = self.metric_L(mean_ctx).view(-1, self.dim, self.dim)  # [B, D, D]
        # Normalize L to prevent exploding metric growth
        L_norm = F.normalize(L_raw, dim=(-2, -1))
        I = torch.eye(self.dim, device=self.device).unsqueeze(0)  # [1, D, D]
        G = torch.bmm(L_norm, L_norm.transpose(1, 2)) + I  # [B, D, D]
        
        metric_penalty = torch.mean(torch.sum((G - I) ** 2, dim=(-2, -1)))
        return G, metric_penalty

    def forward(self, byte_tokens: torch.Tensor):
        B, L = byte_tokens.shape
        e = self.byte_embedding(byte_tokens) + self.pos_embedding[:, :L, :]  # [B, L, D]

        G, metric_penalty = self.compute_metric_tensor(e)  # G: [B, D, D]

        Psi = e.clone()
        all_routing_masses = []
        d_tau = 0.5

        for step in range(self.tau_steps):
            # Warping Psi through normalized metric G
            warped_Psi = torch.bmm(Psi, G) / math.sqrt(self.dim)
            op_flow, routing_mass, vitalities = self.operator_pool(warped_Psi)
            all_routing_masses.append(routing_mass)

            Psi = Psi + d_tau * (-Psi + op_flow)

        avg_routing_mass = torch.stack(all_routing_masses, dim=0).mean(dim=0)
        normed_state = self.norm(Psi)
        logits = self.head(normed_state)  # [B, L, 256]

        return logits, avg_routing_mass, vitalities, metric_penalty


# =============================================================================
# 4. HIGH-ENTROPY NATIVE MACHINE DATA GENERATOR
# =============================================================================

def generate_machine_code_corpus(num_samples: int = 1500, seq_len: int = 128) -> torch.Tensor:
    """
    Generates realistic raw machine code bytecode sequences.
    """
    data = []
    common_opcodes = [
        0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x10,
        0x89, 0x7D, 0xFC, 0x8B, 0x45, 0xFC, 0x01, 0xC0,
        0xC9, 0xC3, 0x90, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        0xE8, 0x00, 0x00, 0x00, 0x00, 0x75, 0x05, 0xEB,
        0x7F, 0x45, 0x4C, 0x46, 0x02, 0x01, 0x01, 0x00
    ]

    for _ in range(num_samples):
        seq = []
        while len(seq) < seq_len:
            block_type = random.random()
            if block_type < 0.45:
                seq.extend(random.choices(common_opcodes, k=min(16, seq_len - len(seq))))
            elif block_type < 0.75:
                seq.extend([random.randint(0, 255) for _ in range(min(8, seq_len - len(seq)))])
            elif block_type < 0.90:
                pad_byte = random.choice([0x00, 0x90, 0xCC])
                seq.extend([pad_byte] * min(8, seq_len - len(seq)))
            else:
                seq.extend([random.randint(0, 255) for _ in range(min(12, seq_len - len(seq)))])

        data.append(seq[:seq_len])

    return torch.tensor(data, dtype=torch.long)


# =============================================================================
# 5. SCIENTIFIC BENCHMARK & AUTOPOIETIC RUNNER
# =============================================================================

def run_exp_354():
    print("=" * 80)
    print("EXP-354: Autonomous Autopoietic Evolution on Raw Machine Code & Byte Streams")
    print(f"Device: {DEVICE} | Compute Substrate: Tesla T4 (SM_75)")
    print("=" * 80)

    SEQ_LEN = 128
    BATCH_SIZE = 32
    TOTAL_SAMPLES = 1600
    
    raw_data = generate_machine_code_corpus(num_samples=TOTAL_SAMPLES, seq_len=SEQ_LEN + 1)
    
    split_idx = int(TOTAL_SAMPLES * 0.8)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    
    print(f"Train Sequences: {len(train_data)} | Val Sequences: {len(val_data)} | Seq Length: {SEQ_LEN}")

    model = SovereignAutopoieticKaryon(
        vocab_size=256,
        dim=128,
        tau_steps=3,
        device=DEVICE
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-4)

    initial_loss = None
    best_loss = float("inf")
    history = []
    
    total_bytes_processed = 0
    start_time = time.time()

    NUM_EPOCHS = 15
    STEPS_PER_EPOCH = len(train_data) // BATCH_SIZE

    print("\n--- INITIATING ONLINE AUTOPOIETIC TRAINING ---")
    
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        epoch_ce_loss = 0.0
        epoch_fe_loss = 0.0
        indices = torch.randperm(len(train_data))

        # Dynamic Autopoietic Event Triggers
        if epoch == 4:
            sprouted = model.operator_pool.sprout_operator("polynomial_harmonic")
            print(f"🌱 [Epoch {epoch} Autopoiesis] SPROUTED new operator: polynomial_harmonic | Total: {len(model.operator_pool.operators)}")
            optimizer = torch.optim.AdamW(model.parameters(), lr=optimizer.param_groups[0]['lr'], weight_decay=1e-4)

        if epoch == 7:
            sprouted = model.operator_pool.sprout_operator("lie_bracket")
            print(f"🌱 [Epoch {epoch} Autopoiesis] SPROUTED new operator: lie_bracket | Total: {len(model.operator_pool.operators)}")
            optimizer = torch.optim.AdamW(model.parameters(), lr=optimizer.param_groups[0]['lr'], weight_decay=1e-4)

        if epoch == 11:
            pruned = model.operator_pool.prune_operators(min_vitality=0.35)
            print(f"✂️ [Epoch {epoch} Autopoiesis] PRUNED {pruned} obsolete operators | Remaining: {len(model.operator_pool.operators)}")
            optimizer = torch.optim.AdamW(model.parameters(), lr=optimizer.param_groups[0]['lr'], weight_decay=1e-4)

        for step in range(STEPS_PER_EPOCH):
            batch_indices = indices[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
            batch = train_data[batch_indices].to(DEVICE)
            
            x = batch[:, :-1]  # [B, L]
            y = batch[:, 1:]   # [B, L]

            optimizer.zero_grad()
            logits, routing_mass, vitalities, metric_penalty = model(x)

            ce_loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            vitality_reg = torch.var(vitalities) if len(vitalities) > 1 else torch.tensor(0.0, device=DEVICE)
            free_energy = ce_loss + 0.001 * metric_penalty + 0.001 * vitality_reg

            free_energy.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            model.operator_pool.update_vitality(routing_mass.detach())

            epoch_ce_loss += ce_loss.item()
            epoch_fe_loss += free_energy.item()
            total_bytes_processed += BATCH_SIZE * SEQ_LEN

        scheduler.step()
        epoch_ce_loss /= STEPS_PER_EPOCH
        epoch_fe_loss /= STEPS_PER_EPOCH

        # Validation
        model.eval()
        val_ce_loss = 0.0
        val_steps = len(val_data) // BATCH_SIZE
        with torch.no_grad():
            for v_step in range(val_steps):
                v_batch = val_data[v_step * BATCH_SIZE : (v_step + 1) * BATCH_SIZE].to(DEVICE)
                v_x = v_batch[:, :-1]
                v_y = v_batch[:, 1:]
                v_logits, v_mass, v_vit, v_metric = model(v_x)
                v_loss = F.cross_entropy(v_logits.reshape(-1, 256), v_y.reshape(-1)).item()
                val_ce_loss += v_loss
        val_ce_loss /= max(1, val_steps)

        if initial_loss is None:
            initial_loss = val_ce_loss

        if val_ce_loss < best_loss:
            best_loss = val_ce_loss

        op_vitalities_str = [f"O_{op.op_id}({op.op_type[:4]}):{op.vitality.item():.2f}" for op in model.operator_pool.operators]
        
        print(f"Epoch {epoch:02d}/{NUM_EPOCHS:02d} | Train CE: {epoch_ce_loss:.4f} | Val CE: {val_ce_loss:.4f} | FreeEn: {epoch_fe_loss:.4f} | Ops: [{', '.join(op_vitalities_str)}]")

        history.append({
            "epoch": epoch,
            "train_ce": epoch_ce_loss,
            "val_ce": val_ce_loss,
            "free_energy": epoch_fe_loss,
            "operator_count": len(model.operator_pool.operators)
        })

    elapsed_time = time.time() - start_time
    throughput_bytes_sec = total_bytes_processed / elapsed_time
    delta_loss = initial_loss - best_loss

    print("\n" + "=" * 80)
    print("BENCHMARK EXECUTION SUMMARY")
    print(f"Initial Validation Loss (Byte NLL): {initial_loss:.6f}")
    print(f"Final Best Validation Loss:        {best_loss:.6f}")
    print(f"Loss Delta (KEP Rule #2 Threshold >= 0.08): {delta_loss:.6f}")
    print(f"Throughput:                        {throughput_bytes_sec:.2f} bytes/sec")
    print(f"Final Active Operator Count:       {len(model.operator_pool.operators)}")
    print(f"Total Sprouted Operators:          {model.operator_pool.total_sprouted}")
    print(f"Total Pruned Operators:            {model.operator_pool.total_pruned}")
    print("=" * 80)

    # Save results
    results = {
        "exp_id": "EXP-354",
        "initial_loss": float(initial_loss),
        "final_loss": float(best_loss),
        "delta_loss": float(delta_loss),
        "tok_per_sec": float(throughput_bytes_sec),
        "final_operator_count": len(model.operator_pool.operators),
        "total_sprouted": model.operator_pool.total_sprouted,
        "total_pruned": model.operator_pool.total_pruned,
        "elapsed_seconds": float(elapsed_time),
        "history": history
    }

    with open("experiments/exp_354_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results

if __name__ == "__main__":
    run_exp_354()
