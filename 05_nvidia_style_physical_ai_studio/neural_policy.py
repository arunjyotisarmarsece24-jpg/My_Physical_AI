"""
PyTorch Embodied Action-Chunking Neural Policy Engine.

Auto-scales across local PC (CPU / NVIDIA RTX 4050 CUDA) and Google Colab
GPUs (T4 / L4 / A100). Supports live camera demonstration recording,
synthetic kinematic bootstrapping, training, and real-time closed-loop inference.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def get_compute_device() -> torch.device:
    """Return CUDA device when available (Colab GPU or local RTX), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_hardware_summary() -> dict[str, Any]:
    """Inspect active PyTorch compute device and host hardware metadata."""
    dev = get_compute_device()
    gpu_name = None
    vram_gb = 0.0
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
    return {
        "device": dev.type.upper(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name or "CPU Execution (Install CUDA PyTorch for RTX GPU)",
        "vram_gb": vram_gb,
        "cpu_threads": os.cpu_count() or 1,
    }


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class EmbodiedActionChunkNet(nn.Module):
    """
    Lightweight Action-Chunking Transformer-inspired Residual Policy.
    Maps 14D robot + visual target state -> (chunk_size x 5) future joint + gripper commands.
    """

    def __init__(self, obs_dim: int = 14, action_dim: int = 5, chunk_size: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, chunk_size * action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(obs)
        out = self.head(feat)
        return out.view(-1, self.chunk_size, self.action_dim)


class EmbodiedPolicyManager:
    """Manages demonstration buffers, PyTorch training, checkpoints, and temporal ensembling."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        chunk_size: int = 6,
    ):
        self.device = get_compute_device()
        self.chunk_size = chunk_size
        self.model = EmbodiedActionChunkNet(chunk_size=chunk_size).to(self.device)
        self.checkpoint_path = Path(
            checkpoint_path
            or Path(__file__).resolve().parent / "checkpoints" / "embodied_policy.pt"
        )
        self.recording = False
        self.demo_obs: list[np.ndarray] = []
        self.demo_act: list[np.ndarray] = []
        self.is_trained = False
        self.last_loss: float | None = None
        self.loss_history: list[float] = []
        self._chunk_queue: deque[np.ndarray] = deque()

        if self.checkpoint_path.exists():
            self.load(self.checkpoint_path)

    def toggle_recording(self) -> bool:
        self.recording = not self.recording
        return self.recording

    def clear_demos(self) -> None:
        self.demo_obs.clear()
        self.demo_act.clear()

    def record_step(self, obs: np.ndarray, action_5d: np.ndarray) -> None:
        if self.recording:
            self.demo_obs.append(np.asarray(obs, dtype=np.float32))
            self.demo_act.append(np.asarray(action_5d, dtype=np.float32))

    def seed_synthetic_demonstrations(self, twin: Any, episodes: int = 5, steps_per_ep: int = 50) -> int:
        """
        Generate physically consistent DLS-IK reach-and-grasp trajectories so users
        can benchmark GPU/CPU neural policy training immediately without hardware.
        """
        rng = np.random.default_rng(123)
        saved_q = twin.q.copy()
        saved_qd = twin.qd.copy()
        added = 0

        for ep in range(episodes):
            q = np.array([0.0, 0.7, -0.9, -0.3], dtype=np.float64)
            cx = float(rng.uniform(0.24, 0.48))
            cy = float(rng.uniform(-0.26, 0.26))
            cz = float(rng.uniform(0.14, 0.44))
            for s in range(steps_per_ep):
                phase = s / max(1, steps_per_ep - 1)
                tx = cx + 0.08 * np.cos(2.0 * np.pi * phase + ep)
                ty = cy + 0.08 * np.sin(2.0 * np.pi * phase + ep)
                tz = cz + 0.05 * np.sin(4.0 * np.pi * phase)
                target = np.array([tx, ty, tz], dtype=np.float64)

                # Compute DLS step directly
                twin.q = q.copy()
                ee = twin.forward_kinematics(q)[-1]
                q_next = twin.solve_ik_step(target, dt=0.04, rate=8.5)
                grip = 0.0 if phase > 0.65 else 1.0

                obs = np.concatenate([q, np.zeros(4), ee, target]).astype(np.float32)
                act = np.concatenate([q_next, [grip]]).astype(np.float32)
                self.demo_obs.append(obs)
                self.demo_act.append(act)
                q = q_next
                added += 1

        twin.q = saved_q
        twin.qd = saved_qd
        return added

    def _build_chunk_dataset(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self.demo_obs)
        obs_arr = np.stack(self.demo_obs, axis=0)
        act_arr = np.stack(self.demo_act, axis=0)

        X_list, Y_list = [], []
        for i in range(n):
            chunk = []
            for k in range(self.chunk_size):
                idx = min(n - 1, i + k)
                chunk.append(act_arr[idx])
            X_list.append(obs_arr[i])
            Y_list.append(np.stack(chunk, axis=0))

        X = torch.from_numpy(np.stack(X_list, axis=0)).float()
        Y = torch.from_numpy(np.stack(Y_list, axis=0)).float()
        return X, Y

    def train(self, twin: Any = None, epochs: int = 35, batch_size: int = 32, lr: float = 1.5e-3) -> dict[str, Any]:
        """Train the action-chunking policy on recorded (or bootstrapped) demos."""
        if len(self.demo_obs) < 24 and twin is not None:
            self.seed_synthetic_demonstrations(twin)

        if len(self.demo_obs) < 8:
            raise ValueError("Not enough demonstration steps to train neural policy.")

        X, Y = self._build_chunk_dataset()
        dataset = TensorDataset(X, Y)
        loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)

        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        criterion = nn.SmoothL1Loss()

        losses: list[float] = []
        for _ in range(epochs):
            ep_loss = 0.0
            batches = 0
            for bx, by in loader:
                bx = bx.to(self.device)
                by = by.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                pred = self.model(bx)
                loss = criterion(pred, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                ep_loss += float(loss.item())
                batches += 1
            scheduler.step()
            losses.append(round(ep_loss / max(1, batches), 6))

        self.loss_history = losses
        self.last_loss = losses[-1]
        self.is_trained = True
        self._chunk_queue.clear()
        self.save(self.checkpoint_path)

        return {
            "epochs": epochs,
            "samples": len(dataset),
            "final_loss": self.last_loss,
            "loss_history": losses,
            "device": self.device.type.upper(),
            "checkpoint": str(self.checkpoint_path),
        }

    @torch.inference_mode()
    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        """Predict next 5D robot command using temporal chunk execution."""
        if not self._chunk_queue:
            self.model.eval()
            x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(self.device)
            chunk = self.model(x).squeeze(0).cpu().numpy()
            for step_act in chunk[: max(1, self.chunk_size // 2)]:
                self._chunk_queue.append(step_act)
        return self._chunk_queue.popleft()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "last_loss": self.last_loss,
                "loss_history": self.loss_history,
                "chunk_size": self.chunk_size,
            },
            p,
        )

    def load(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        ckpt = torch.load(p, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state"])
        self.last_loss = ckpt.get("last_loss")
        self.loss_history = ckpt.get("loss_history", [])
        self.is_trained = True
        return True

    def status_dict(self) -> dict[str, Any]:
        return {
            "recording": self.recording,
            "demo_steps": len(self.demo_obs),
            "is_trained": self.is_trained,
            "last_loss": self.last_loss,
            "device": self.device.type.upper(),
            "chunk_size": self.chunk_size,
        }
