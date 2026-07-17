"""Forward hooks for capturing the residual stream.

For each transformer block we register one forward hook. Inside the
`record(positions)` context, each hook slices the requested token
positions out of that block's output and stores one vector per position.
Full sequences are never dumped.

Result shape:
    dict[position_name -> torch.Tensor (n_layers, d_model)]

The "residual stream at layer L" is defined here as the *output* of block
L, before layer normalisation of the next block. Standard convention.

Usage:
    cap = ResidualCapture(model).attach()
    with cap.record({"pre_emit": 137, "asst_first": 100, "post_constr": 42}):
        with torch.no_grad():
            model(input_ids=full_ids)
    residuals = cap.get()   # {name: Tensor(n_layers, d_model)}
    cap.detach()

Positions outside [0, seq_len) get NaN vectors — probe.py filters them.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional

import torch


# Known paths to the ModuleList of decoder blocks in various HF architectures.
_LAYER_PATHS = (
    "model.layers",          # Qwen2/Qwen3/Llama-style: model = XForCausalLM, model.model.layers
    "transformer.h",         # GPT-2-style
    "gpt_neox.layers",       # Pythia
    "layers",                # bare backbone
)


class ResidualCapture:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.layers: List[torch.nn.Module] = self._find_layers(model)
        self.n_layers = len(self.layers)
        self.d_model = self._infer_d_model(model)
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._positions: Optional[Dict[str, int]] = None
        self._buffer: Optional[Dict[str, List[Optional[torch.Tensor]]]] = None

    # -- setup --

    def _find_layers(self, model) -> List[torch.nn.Module]:
        for path in _LAYER_PATHS:
            obj = model
            ok = True
            for attr in path.split("."):
                if not hasattr(obj, attr):
                    ok = False
                    break
                obj = getattr(obj, attr)
            if ok and hasattr(obj, "__len__") and len(obj) > 0:
                return list(obj)
        raise RuntimeError(
            "could not locate transformer block list on model; extend _LAYER_PATHS"
        )

    def _infer_d_model(self, model) -> int:
        cfg = getattr(model, "config", None)
        for k in ("hidden_size", "n_embd", "d_model"):
            if cfg is not None and hasattr(cfg, k):
                return int(getattr(cfg, k))
        raise RuntimeError("could not infer d_model from model.config")

    def attach(self) -> "ResidualCapture":
        if self._hooks:
            return self
        for i, block in enumerate(self.layers):
            h = block.register_forward_hook(self._make_hook(i))
            self._hooks.append(h)
        return self

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # -- hook body --

    def _make_hook(self, layer_idx: int):
        def hook(_module, _inputs, output):
            if self._buffer is None or self._positions is None:
                return
            # HF decoder blocks return (hidden, ...) or just hidden.
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            # hidden: (batch, seq_len, d_model). We always run batch=1.
            if hidden.dim() != 3:
                return
            seq_len = hidden.shape[1]
            for name, pos in self._positions.items():
                if pos is None or pos < 0 or pos >= seq_len:
                    continue  # leave slot as None -> NaN in .get()
                # NOTE: the cast and the device move MUST stay two separate ops.
                # A fused `.to("cpu", dtype=torch.float32)` on an MPS float16
                # tensor silently returns unrelated memory (see validate_capture
                # and NOTES.md). It fails without warning, producing
                # plausible-looking-but-garbage vectors.
                vec = hidden[0, pos, :].detach().float().cpu().clone()
                self._buffer[name][layer_idx] = vec
        return hook

    # -- record window --

    @contextmanager
    def record(self, positions: Dict[str, Optional[int]]):
        """Activate capture at the given (name -> token index) mapping.

        A None or out-of-range index results in a NaN vector at .get() time
        for that (position, layer). This lets the caller pass 'position not
        found' without special-casing it upstream.
        """
        prev_pos, prev_buf = self._positions, self._buffer
        self._positions = dict(positions)
        self._buffer = {name: [None] * self.n_layers for name in positions}
        try:
            yield
        finally:
            # freeze buffer for .get(); restore previous state
            self._frozen = (self._positions, self._buffer)
            self._positions, self._buffer = prev_pos, prev_buf

    def get(self) -> Dict[str, torch.Tensor]:
        """Return {name: Tensor(n_layers, d_model)}, filling missing with NaN."""
        if not hasattr(self, "_frozen"):
            raise RuntimeError("call .get() only after exiting a record() block")
        _, buf = self._frozen
        out: Dict[str, torch.Tensor] = {}
        for name, vecs in buf.items():
            stacked = torch.stack(
                [
                    v if v is not None
                    else torch.full((self.d_model,), float("nan"), dtype=torch.float32)
                    for v in vecs
                ],
                dim=0,
            )
            out[name] = stacked
        return out


class CaptureValidationError(RuntimeError):
    """Raised when hook-captured residuals disagree with output_hidden_states."""


def validate_capture(capture: "ResidualCapture", model, seq_len: int = 24) -> None:
    """Tripwire: assert the hooks capture what HF itself reports. Call at startup.

    Runs one short forward with hooks active and `output_hidden_states=True`, then
    demands *bit-exact* agreement. Both paths read the same block outputs, so any
    nonzero difference means the capture path is corrupting data.

    Ground truth: `hidden_states[L+1]` is the output of block L, for L in
    [0, n_layers-2]. The final entry `hidden_states[n_layers]` is post-final-norm
    and is NOT block n_layers-1's raw output, so the last block is not comparable
    here and is excluded.

    Motivation: on MPS+float16 a fused `.to("cpu", dtype=...)` returned garbage
    that was finite, correctly shaped, and plausibly scaled. A whole collection
    run was voided before anyone noticed. This check is cheap; always run it.

    Raises CaptureValidationError on any mismatch.
    """
    device = next(model.parameters()).device
    n = capture.n_layers
    if n < 2:
        raise CaptureValidationError(f"need >=2 blocks to validate, found {n}")

    # Arbitrary in-vocab ids; content is irrelevant, we only compare two readouts
    # of the same forward pass.
    vocab = int(getattr(model.config, "vocab_size", 32000))
    ids = (torch.arange(seq_len, dtype=torch.long) % max(vocab - 1000, 1) + 1000)
    ids = ids.unsqueeze(0).to(device)
    pos = seq_len - 2

    was_attached = bool(capture._hooks)
    prev_frozen = getattr(capture, "_frozen", None)
    if not was_attached:
        capture.attach()
    try:
        with capture.record({"__selftest__": pos}):
            with torch.no_grad():
                out = model(input_ids=ids, output_hidden_states=True)
        if out.hidden_states is None or len(out.hidden_states) < n + 1:
            raise CaptureValidationError(
                f"model returned {0 if out.hidden_states is None else len(out.hidden_states)} "
                f"hidden_states; expected {n + 1}. Cannot validate."
            )
        got = capture.get()["__selftest__"][: n - 1]
        ref = torch.stack(
            [out.hidden_states[L + 1][0, pos, :].float().cpu() for L in range(n - 1)]
        )
    finally:
        if not was_attached:
            capture.detach()
        if prev_frozen is not None:
            capture._frozen = prev_frozen
        elif hasattr(capture, "_frozen"):
            del capture._frozen

    if torch.isnan(got).any():
        raise CaptureValidationError(
            f"capture produced NaN at position {pos} of a {seq_len}-token sequence; "
            "hooks did not fire or the position was rejected."
        )

    # The exact signature of the MPS+fp16 bug: every layer reads back the same vector.
    if all(torch.equal(got[0], got[L]) for L in range(1, n - 1)):
        raise CaptureValidationError(
            f"all {n - 1} captured layers are byte-identical — the layer dimension "
            "carries no information. The capture path is reading a single stale buffer."
        )

    delta = (got - ref).abs().max().item()
    if delta != 0.0:
        bad = [L for L in range(n - 1)
               if (got[L] - ref[L]).abs().max().item() != 0.0]
        raise CaptureValidationError(
            f"captured residuals disagree with output_hidden_states: "
            f"max|hook-ref|={delta:.6g} across layers 0-{n - 2}; "
            f"{len(bad)} layer(s) mismatch (first: {bad[:5]}). "
            f"device={device}, dtype={next(model.parameters()).dtype}. "
            "Do NOT collect with this configuration."
        )
