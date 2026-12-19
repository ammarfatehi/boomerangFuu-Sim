"""Cross-platform submission agent wrappers for Boomerang Fu AI Competition.

Shared environment contract:
- Observation: flat float32 array, width 179 (v1), 277 (v2) or 167 (v3)
- Action:      np.ndarray of shape (5,),   dtype float32
               [move_x, move_y, throw_hold, dash, slash]
               low=[-1, -1, 0, 0, 0], high=[1, 1, 1, 1, 1]
- Latency:     Strictly < 5.0 ms per forward pass on CPU.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

OBS_DIM: int = 179
# Obs v2 (opt-in via `obs_version = 2` on the agent class): the human-visible layout, 277 floats.
# Independent of v1's indices; see training/README.md.
OBS_DIM_V2: int = 277
OBS_DIM_V3: int = 167
OBS_DIMS: dict[int, int] = {1: OBS_DIM, 2: OBS_DIM_V2, 3: OBS_DIM_V3}


def obs_dim_for_version(version: int) -> int:
    """Per-agent observation length for an obs version (1 -> 179, 2 -> 277, 3 -> 167)."""
    try:
        return OBS_DIMS[int(version)]
    except KeyError:
        raise ValueError(f"obs_version must be one of {sorted(OBS_DIMS)}, got {version!r}") from None


def agent_obs_version(agent: Any) -> int:
    """The obs version an agent declares via its `obs_version` attribute (default 1)."""
    v = int(getattr(agent, "obs_version", 1) or 1)
    obs_dim_for_version(v)
    return v
ACTION_DIM: int = 5
ACTION_LOW: np.ndarray = np.array([-1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
ACTION_HIGH: np.ndarray = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

# Clamp extreme inputs before linear layers so pathological boundary tests
# (e.g. +/- 1e6) never overflow activations into NaN/Inf.
_OBS_CLIP_LIMIT: float = 100.0


def prepare_obs(
    obs: np.ndarray, *, clip_limit: float = _OBS_CLIP_LIMIT, obs_dim: int = OBS_DIM
) -> np.ndarray:
    """Validate and coerce an observation vector to a finite float32 (obs_dim,) array."""
    arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    if arr.shape[0] != obs_dim:
        raise ValueError(f"Expected observation of length {obs_dim}, got shape {np.shape(obs)}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=clip_limit, neginf=-clip_limit)
    return np.clip(arr, -clip_limit, clip_limit).astype(np.float32, copy=False)


def raw_logits_to_action(raw: np.ndarray, *, binary_buttons: bool = True) -> np.ndarray:
    """Map unconstrained 5-element network logits into a valid float32(5,) action."""
    vec = np.asarray(raw, dtype=np.float32).reshape(-1)
    if vec.shape[0] != ACTION_DIM:
        raise ValueError(f"Expected action vector of length {ACTION_DIM}, got shape {raw.shape}")
    vec = np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0)
    out = np.empty(ACTION_DIM, dtype=np.float32)
    out[0] = np.tanh(vec[0])
    out[1] = np.tanh(vec[1])
    if binary_buttons:
        out[2] = 1.0 if vec[2] > 0.0 else 0.0
        out[3] = 1.0 if vec[3] > 0.0 else 0.0
        out[4] = 1.0 if vec[4] > 0.0 else 0.0
    else:
        clamped = np.clip(vec[2:5], -20.0, 20.0)
        out[2:5] = 1.0 / (1.0 + np.exp(-clamped))
    return np.clip(out, ACTION_LOW, ACTION_HIGH).astype(np.float32, copy=False)


def clip_action(action: np.ndarray) -> np.ndarray:
    """Clip a 5-element action vector into valid contract bounds as float32."""
    vec = np.asarray(action, dtype=np.float32).reshape(-1)
    if vec.shape[0] != ACTION_DIM:
        raise ValueError(f"Expected action vector of length {ACTION_DIM}, got shape {action.shape}")
    vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(vec, ACTION_LOW, ACTION_HIGH).astype(np.float32, copy=False)


class BaseAgent(ABC):
    """Minimal submission interface required by the validator and tournament runner.

    Use obs_version 2 for 277 floats or 3 for the 167-float Week 1 duel layout.
    """

    obs_version: int = 1

    @abstractmethod
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Compute a float32 action of shape (5,) from a flat float32 observation."""

    def reset(self) -> None:
        """Optional episode-start hook for stateful/recurrent agents."""


class OnnxAgent(BaseAgent):
    """CPU-only ONNX Runtime submission wrapper (`CPUExecutionProvider`)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        apply_activation: bool = False,
        binary_buttons: bool = True,
        intra_op_num_threads: int = 1,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for OnnxAgent. Install with `uv sync --extra train` "
                "or `pip install onnxruntime`."
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(intra_op_num_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise ValueError(f"ONNX model {self.model_path} must have at least 1 input and 1 output.")

        if inputs[0].shape and inputs[0].shape[-1] == OBS_DIM_V3:
            self.obs_version = 3
        self._input_name: str = inputs[0].name
        self._output_name: str = outputs[0].name
        self._input_rank: int = len(inputs[0].shape) if inputs[0].shape is not None else 2
        self._apply_activation = bool(apply_activation)
        self._binary_buttons = bool(binary_buttons)

    def act(self, obs: np.ndarray) -> np.ndarray:
        vec = prepare_obs(obs, obs_dim=obs_dim_for_version(self.obs_version))
        inp = vec.reshape(1, -1) if self._input_rank >= 2 else vec
        raw = self._session.run([self._output_name], {self._input_name: inp})[0]
        if self._apply_activation:
            return raw_logits_to_action(raw, binary_buttons=self._binary_buttons)
        return clip_action(raw)


def _build_torch_mlp(
    obs_dim: int,
    hidden_sizes: list[int],
    action_dim: int,
    activation: str = "tanh",
) -> Any:
    """Reconstruct a deterministic PyTorch MLP actor matching `train_ppo.py` checkpoints."""
    from torch import nn

    act_cls = nn.Tanh if activation.lower() == "tanh" else nn.ReLU
    layers: list[nn.Module] = []
    in_dim = obs_dim
    for hidden in hidden_sizes:
        layers.append(nn.Linear(in_dim, int(hidden)))
        layers.append(act_cls())
        in_dim = int(hidden)
    layers.append(nn.Linear(in_dim, action_dim))
    return nn.Sequential(*layers)


class TorchAgent(BaseAgent):
    """CPU-safe PyTorch submission wrapper (`map_location='cpu'`, `eval()`, `inference_mode()`).

    Supports:
    - `bfu_ppo_v1` state-dict checkpoints exported by `training/train_ppo.py` (loaded with
      `weights_only=True`).
    - TorchScript archives (`.pt` / `.ts`) loaded via `torch.jit.load(..., map_location="cpu")`.
    - Serialized `torch.nn.Module` checkpoints loaded via `torch.load(..., map_location="cpu")`.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        apply_activation: bool | None = None,
        binary_buttons: bool = True,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for TorchAgent. Install with `uv sync --extra train` "
                "or `pip install torch`."
            ) from exc

        self._torch = torch
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"PyTorch checkpoint not found: {self.checkpoint_path}")

        self._obs_mean: np.ndarray | None = None
        self._obs_inv_std: np.ndarray | None = None
        self._binary_buttons = bool(binary_buttons)

        model, default_apply_act = self._load_checkpoint(torch, self.checkpoint_path)
        model.to("cpu")
        model.eval()
        self._model = model
        self._apply_activation = (
            default_apply_act if apply_activation is None else bool(apply_activation)
        )

    def _load_checkpoint(self, torch: Any, path: Path) -> tuple[Any, bool]:
        # 1. Try TorchScript first (fast and self-contained).
        try:
            scripted = torch.jit.load(str(path), map_location="cpu")
            return scripted, False
        except (RuntimeError, ValueError, OSError, EOFError) as exc:
            logger.debug("Checkpoint %s is not a TorchScript archive: %s", path, exc)

        # 2. Try safe weights_only=True dict checkpoint (used by train_ppo.py).
        try:
            payload = torch.load(str(path), map_location="cpu", weights_only=True)
        except (RuntimeError, ValueError, OSError, TypeError, pickle.UnpicklingError) as exc:
            logger.debug(
                "Falling back to weights_only=False for checkpoint %s: %s", path, exc
            )
            # 3. Fallback for user-supplied pickled nn.Module checkpoints.
            payload = torch.load(str(path), map_location="cpu", weights_only=False)

        if isinstance(payload, dict) and payload.get("format") == "bfu_ppo_v1":
            obs_dim = int(payload.get("obs_dim", OBS_DIM))
            self.obs_version = int(payload.get("obs_version", 1))
            if obs_dim != obs_dim_for_version(self.obs_version):
                raise ValueError("Checkpoint observation layout mismatch")
            action_dim = int(payload.get("action_dim", ACTION_DIM))
            hidden_sizes = [int(h) for h in payload.get("hidden_sizes", [128, 128])]
            activation = str(payload.get("activation", "tanh"))
            model = _build_torch_mlp(obs_dim, hidden_sizes, action_dim, activation=activation)
            model.load_state_dict(payload["actor_state_dict"])

            if "obs_mean" in payload and "obs_var" in payload:
                mean_raw = payload["obs_mean"]
                var_raw = payload["obs_var"]
                if hasattr(mean_raw, "detach"):
                    mean_raw = mean_raw.detach().cpu().numpy()
                if hasattr(var_raw, "detach"):
                    var_raw = var_raw.detach().cpu().numpy()
                mean = np.asarray(mean_raw, dtype=np.float32).reshape(obs_dim_for_version(self.obs_version))
                var = np.asarray(var_raw, dtype=np.float32).reshape(obs_dim_for_version(self.obs_version))
                self._obs_mean = mean
                self._obs_inv_std = 1.0 / np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)

            return model, True

        if isinstance(payload, torch.nn.Module):
            return payload, False

        raise ValueError(
            f"Unsupported PyTorch checkpoint format in {path}. Expected a `bfu_ppo_v1` dict, "
            "a TorchScript archive, or a `torch.nn.Module`."
        )

    def act(self, obs: np.ndarray) -> np.ndarray:
        vec = prepare_obs(obs, obs_dim=obs_dim_for_version(self.obs_version))
        if self._obs_mean is not None and self._obs_inv_std is not None:
            vec = np.clip((vec - self._obs_mean) * self._obs_inv_std, -10.0, 10.0).astype(
                np.float32, copy=False
            )
        tensor = self._torch.from_numpy(vec).unsqueeze(0)
        with self._torch.inference_mode():
            out = self._model(tensor)
            if isinstance(out, (tuple, list)):
                out = out[0]
            raw = out.detach().cpu().numpy()
        if self._apply_activation:
            return raw_logits_to_action(raw, binary_buttons=self._binary_buttons)
        return clip_action(raw)


class NumpyMLPSubmission(BaseAgent):
    """Fast pure-NumPy 2-hidden-layer MLP submission wrapper (zero PyTorch/ONNX dependency).

    Runs in ~0.02 ms on CPU, validates cleanly without PyTorch or ONNX Runtime installed,
    and can optionally load trained weights from a `.npz` archive exported by `train_ppo.py`.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        hidden_sizes: tuple[int, ...] = (64, 64),
        seed: int = 2026,
        binary_buttons: bool = True,
    ) -> None:
        self._binary_buttons = bool(binary_buttons)
        self._obs_mean: np.ndarray | None = None
        self._obs_inv_std: np.ndarray | None = None
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []

        if weights_path is not None:
            self._load_npz(Path(weights_path))
        else:
            self._init_deterministic(hidden_sizes=hidden_sizes, seed=seed)

    def _init_deterministic(self, *, hidden_sizes: tuple[int, ...], seed: int) -> None:
        rng = np.random.default_rng(seed)
        dims = [OBS_DIM, *hidden_sizes, ACTION_DIM]
        for idx in range(len(dims) - 1):
            fan_in, fan_out = dims[idx], dims[idx + 1]
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            w = rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float32)
            b = np.zeros(fan_out, dtype=np.float32)
            self._weights.append(w)
            self._biases.append(b)

    def _load_npz(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"NumPy weights file not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            self.obs_version = int(data["obs_version"]) if "obs_version" in data else 1
            layer_idx = 0
            while f"w{layer_idx}" in data and f"b{layer_idx}" in data:
                self._weights.append(np.asarray(data[f"w{layer_idx}"], dtype=np.float32))
                self._biases.append(np.asarray(data[f"b{layer_idx}"], dtype=np.float32))
                layer_idx += 1
            if not self._weights:
                raise ValueError(f"No layer weights (w0/b0, ...) found in {path}")
            if self._weights[0].shape[0] != obs_dim_for_version(self.obs_version):
                raise ValueError("Checkpoint observation layout mismatch")
            if "obs_mean" in data and "obs_var" in data:
                self._obs_mean = np.asarray(data["obs_mean"], dtype=np.float32).reshape(obs_dim_for_version(self.obs_version))
                var = np.asarray(data["obs_var"], dtype=np.float32).reshape(obs_dim_for_version(self.obs_version))
                self._obs_inv_std = 1.0 / np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)

    def save_npz(self, path: str | Path) -> Path:
        """Persist MLP weights to a portable `.npz` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for idx, (w, b) in enumerate(zip(self._weights, self._biases, strict=True)):
            arrays[f"w{idx}"] = w.astype(np.float32, copy=False)
            arrays[f"b{idx}"] = b.astype(np.float32, copy=False)
        if self._obs_mean is not None and self._obs_inv_std is not None:
            arrays["obs_mean"] = self._obs_mean.astype(np.float32, copy=False)
            arrays["obs_var"] = (1.0 / np.square(self._obs_inv_std)).astype(np.float32, copy=False)
        arrays["obs_version"] = np.array(self.obs_version)
        np.savez(out_path, **arrays)
        return out_path

    @classmethod
    def from_npz(cls, path: str | Path, *, binary_buttons: bool = True) -> NumpyMLPSubmission:
        return cls(weights_path=path, binary_buttons=binary_buttons)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = prepare_obs(obs, obs_dim=obs_dim_for_version(self.obs_version))
        if self._obs_mean is not None and self._obs_inv_std is not None:
            x = np.clip((x - self._obs_mean) * self._obs_inv_std, -10.0, 10.0).astype(
                np.float32, copy=False
            )
        for idx, (w, b) in enumerate(zip(self._weights, self._biases, strict=True)):
            x = x @ w + b
            if idx < len(self._weights) - 1:
                x = np.tanh(x)
        return raw_logits_to_action(x, binary_buttons=self._binary_buttons)


def _instantiate_target(target: Any, model_path: str | Path | None, kwargs: dict[str, Any]) -> Any:
    """Instantiate an agent class or factory function cleanly."""
    if not callable(target):
        if hasattr(target, "act") and callable(target.act):
            return target
        raise TypeError(f"Loaded agent target {target!r} is neither callable nor an agent instance.")

    if model_path is not None:
        return target(str(model_path), **kwargs)
    return target(**kwargs)


def _discover_agent_in_module(module: Any, module_label: str) -> Any:
    """Auto-discover a submission class or factory exported by a Python file."""
    for factory_name in ("create_agent", "load_agent", "make_agent", "build_agent"):
        fn = getattr(module, factory_name, None)
        if callable(fn):
            return fn

    for preferred_name in ("SubmissionAgent", "Agent", "Submission", "Policy"):
        cls = getattr(module, preferred_name, None)
        if inspect.isclass(cls) and callable(getattr(cls, "act", None)):
            return cls

    subclasses: list[type] = []
    duck_classes: list[type] = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ != module.__name__:
            continue
        if obj is BaseAgent:
            continue
        if issubclass(obj, BaseAgent) and not inspect.isabstract(obj):
            subclasses.append(obj)
        elif callable(getattr(obj, "act", None)):
            duck_classes.append(obj)

    candidates = subclasses or duck_classes
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        names = ", ".join(c.__name__ for c in candidates)
        raise ValueError(
            f"Multiple agent classes found in {module_label} ({names}). "
            "Specify one explicitly with `<path_or_module>:<ClassName>`."
        )
    raise ValueError(
        f"No agent class or factory found in {module_label}. Export a class implementing "
        "`act(self, obs: np.ndarray) -> np.ndarray` or pass `<path_or_module>:<ClassName>`."
    )


def _load_builtin_bot(alias: str) -> Any:
    """Load one of the built-in bots from `bfu_sim.bots` by alias."""
    key = alias.lower().removeprefix("bot:")
    try:
        from bfu_sim import bots as bfu_bots
    except ImportError as exc:
        raise ImportError(
            f"Built-in bot '{alias}' requires `bfu_sim` to be installed/built."
        ) from exc

    mapping = {
        "random": "RandomBot",
        "randombot": "RandomBot",
        "chaser": "ChaserBot",
        "chaserbot": "ChaserBot",
        "spammer": "BoomerangSpammerBot",
        "boomerangspammer": "BoomerangSpammerBot",
        "boomerangspammerbot": "BoomerangSpammerBot",
    }
    cls_name = mapping.get(key)
    if cls_name is None:
        raise ValueError(
            f"Unknown built-in bot '{alias}'. Choose from: random, chaser, spammer."
        )
    return getattr(bfu_bots, cls_name)()


def load_agent(
    spec: str | Path | None = None,
    *,
    onnx_path: str | Path | None = None,
    torch_path: str | Path | None = None,
    kwargs: dict[str, Any] | None = None,
) -> Any:
    """Load an agent from a module spec, file path, ONNX model, PyTorch checkpoint, or `.npz`.

    Accepted `spec` forms:
    - `"pkg.module:ClassName"`
    - `"path/to/agent.py:ClassName"` or `"path/to/agent.py"`
    - `"path/to/model.onnx"`
    - `"path/to/model.pt"` / `".pth"` / `".ts"`
    - `"path/to/weights.npz"`
    - `"bot:chaser"` / `"bot:spammer"` / `"bot:random"`
    - `"reg:<id>"`: a bot from the central registry (`tournament.submissions.REGISTRY`)
    """
    init_kwargs = dict(kwargs or {})

    if spec is None:
        if onnx_path is not None:
            return OnnxAgent(onnx_path, **init_kwargs)
        if torch_path is not None:
            return TorchAgent(torch_path, **init_kwargs)
        raise ValueError("Must provide an agent spec, `--onnx`, or `--torch`.")

    spec_str = str(spec).strip()
    lower = spec_str.lower()

    if lower.startswith("bot:") or lower in {"random", "chaser", "spammer"}:
        return _load_builtin_bot(spec_str)

    if lower.startswith("reg:"):  # an entry of the central bot registry (~/.bfu/bots.json)
        import sys as _sys

        from tournament.submissions import registry_entry

        entry = registry_entry(spec_str[4:])
        if entry is None:
            raise ValueError(f"no bot {spec_str[4:]!r} in the bot registry")
        if entry.get("path") and str(entry["path"]) not in _sys.path:
            _sys.path.append(str(entry["path"]))
        from training.trace import maybe_trace  # BFU_TRACE_DIR: record obs/actions per tick

        return maybe_trace(load_agent(entry["spec"], kwargs={**(entry.get("kwargs") or {}), **init_kwargs}), entry["id"])

    # Direct artifact file shortcuts (when no custom class spec is given)
    if ":" not in spec_str:
        path_candidate = Path(spec_str)
        if path_candidate.suffix.lower() == ".onnx":
            return OnnxAgent(path_candidate, **init_kwargs)
        if path_candidate.suffix.lower() in {".pt", ".pth", ".ts"}:
            return TorchAgent(path_candidate, **init_kwargs)
        if path_candidate.suffix.lower() == ".npz":
            return NumpyMLPSubmission(weights_path=path_candidate, **init_kwargs)

    # Split optional `:AttrName` while staying safe on Windows drive letters like `C:\...`
    module_part = spec_str
    attr_name: str | None = None
    if ":" in spec_str:
        left, right = spec_str.rsplit(":", 1)
        if right and "/" not in right and "\\" not in right:
            module_part, attr_name = left, right

    model_arg = onnx_path if onnx_path is not None else torch_path

    # File-based module load (`path/to/file.py`)
    file_path = Path(module_part)
    if file_path.suffix == ".py" or file_path.is_file():
        if not file_path.is_file():
            raise FileNotFoundError(f"Agent Python file not found: {file_path}")
        mod_name = f"_bfu_submission_{file_path.stem}_{abs(hash(file_path.resolve()))}"
        spec_obj = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if spec_obj is None or spec_obj.loader is None:
            raise ImportError(f"Could not load Python module from {file_path}")
        module = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(module)
        target = (
            getattr(module, attr_name)
            if attr_name is not None
            else _discover_agent_in_module(module, str(file_path))
        )
        return _instantiate_target(target, model_arg, init_kwargs)

    # Dotted Python module load (`training.agents:NumpyMLPSubmission`)
    module = importlib.import_module(module_part)
    target = (
        getattr(module, attr_name)
        if attr_name is not None
        else _discover_agent_in_module(module, module_part)
    )
    return _instantiate_target(target, model_arg, init_kwargs)
