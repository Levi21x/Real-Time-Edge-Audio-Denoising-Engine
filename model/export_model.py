"""
export_model.py
---------------
Loads the best-model checkpoint and exports it to:
  1. ONNX  → checkpoints/denoiser.onnx       (for the C++ ONNX Runtime path)
  2. TorchScript → checkpoints/denoiser.pt   (alternative LibTorch path)

Both formats are stateless wrappers that accept a single frame
(1, 1, 23) and return gains (1, 1, 22).  The GRU hidden state is
passed in/out explicitly so the C++ real-time loop can maintain it
between callbacks without re-initialising the model.

Usage
~~~~~
    python export_model.py \
        --ckpt ./checkpoints/best_model.pt \
        --out_dir ./checkpoints
"""

import argparse
import os

import torch
import onnx
import onnxruntime as ort
import numpy as np

from rnn_model import DenoisingRNN, INPUT_DIM, OUTPUT_DIM


# ---------------------------------------------------------------------------
# Wrapper that makes hidden state explicit for ONNX export
# ---------------------------------------------------------------------------

class DenoisingRNNExport(torch.nn.Module):
    """
    ONNX-exportable wrapper.
    Inputs  : x (1, 1, 23), h_in (num_layers, 1, hidden_size)
    Outputs : gains (1, 1, 22), h_out (num_layers, 1, hidden_size)
    """

    def __init__(self, model: DenoisingRNN) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        x: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gains, h_out = self.model(x, h_in)
        return gains, h_out


def load_model(ckpt_path: str) -> DenoisingRNN:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg  = ckpt.get("args", {})
    model = DenoisingRNN(
        hidden_size=cfg.get("hidden", 64),
        num_layers=cfg.get("layers", 3),
        dropout=0.0,  # Disable dropout at inference
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[INFO] Loaded checkpoint (epoch={ckpt.get('epoch', '?')}, "
          f"val_loss={ckpt.get('val_loss', '?'):.6f})")
    return model


def export_onnx(model: DenoisingRNN, out_path: str) -> None:
    wrapper = DenoisingRNNExport(model)
    wrapper.eval()

    num_layers  = model.num_layers
    hidden_size = model.hidden_size

    # Dummy inputs for tracing
    dummy_x = torch.randn(1, 1, INPUT_DIM)
    dummy_h = torch.zeros(num_layers, 1, hidden_size)

    print(f"[INFO] Exporting ONNX → {out_path}")
    torch.onnx.export(
        wrapper,
        (dummy_x, dummy_h),
        out_path,
        export_params=True,
        opset_version=17,
        input_names=["x", "h_in"],
        output_names=["gains", "h_out"],
        dynamic_axes={
            "x":     {0: "batch", 1: "seq_len"},
            "h_in":  {1: "batch"},
            "gains": {0: "batch", 1: "seq_len"},
            "h_out": {1: "batch"},
        },
        do_constant_folding=True,
    )

    # Validate the exported model
    onnx_model = onnx.load(out_path)
    onnx.checker.check_model(onnx_model)
    print("[INFO] ONNX model validated ✓")

    # Quick runtime check
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    x_np  = dummy_x.numpy()
    h_np  = dummy_h.numpy()
    outputs = sess.run(None, {"x": x_np, "h_in": h_np})
    gains_np: np.ndarray = np.asarray(outputs[0])
    print(f"[INFO] ONNX Runtime test → gains shape: {gains_np.shape}, "
          f"range: [{gains_np.min():.4f}, {gains_np.max():.4f}]")


def export_torchscript(model: DenoisingRNN, out_path: str) -> None:
    wrapper = DenoisingRNNExport(model)
    wrapper.eval()

    num_layers  = model.num_layers
    hidden_size = model.hidden_size

    dummy_x = torch.randn(1, 1, INPUT_DIM)
    dummy_h = torch.zeros(num_layers, 1, hidden_size)

    print(f"[INFO] Exporting TorchScript → {out_path}")
    scripted: torch.jit.ScriptModule = torch.jit.trace(wrapper, (dummy_x, dummy_h))  # type: ignore[assignment]
    scripted.save(out_path)
    print("[INFO] TorchScript model saved ✓")

    # Verify
    loaded = torch.jit.load(out_path)
    gains, h_out = loaded(dummy_x, dummy_h)
    print(f"[INFO] TorchScript test → gains shape: {gains.shape}, "
          f"range: [{gains.min():.4f}, {gains.max():.4f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained model to ONNX & TorchScript.")
    parser.add_argument("--ckpt",    default="./checkpoints/best_model.pt")
    parser.add_argument("--out_dir", default="./checkpoints")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model = load_model(args.ckpt)

    onnx_path   = os.path.join(args.out_dir, "denoiser.onnx")
    ts_path     = os.path.join(args.out_dir, "denoiser.pt")

    export_onnx(model, onnx_path)
    export_torchscript(model, ts_path)

    print(f"\n[DONE] Exported artefacts:")
    print(f"       ONNX        : {os.path.abspath(onnx_path)}")
    print(f"       TorchScript : {os.path.abspath(ts_path)}")
    print("       Next step   : python test_inference.py --model ./checkpoints/denoiser.onnx"
          " --input <noisy.wav>")


if __name__ == "__main__":
    main()
