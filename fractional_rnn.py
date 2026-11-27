import torch
import torch.nn as nn


class FractionalGRUCell(nn.Module):
    """
    Prototype of a GRU cell with a Grünwald-Letnikov fractional memory term.
    This is the first building block for the thesis: replacing exponential
    forgetting in standard RNNs with power-law memory decay.
    """

    def __init__(self, input_size, hidden_size, alpha=0.8, memory_window=50):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.memory_window = memory_window
        self.gru = nn.GRUCell(input_size, hidden_size)

        # Pre-compute Grünwald-Letnikov coefficients (up to memory_window)
        self.register_buffer("gl_weights", self._gl_coeffs(alpha, memory_window))

    def _gl_coeffs(self, alpha, N):
        w = torch.zeros(N)
        w[0] = 1.0
        for k in range(1, N):
            w[k] = w[k - 1] * (1 - (1 + alpha) / k)
        return w

    def forward(self, x, h, history=None):
        """
        x: current input (batch, input_size)
        h: current hidden state (batch, hidden_size)
        history: list of past hidden states (each of shape (batch, hidden_size))
        """
        h_new = self.gru(x, h)

        if history is not None and len(history) > 0:
            # Take up to memory_window most recent states
            recent = history[-self.memory_window:]
            hist_tensor = torch.stack(recent, dim=0)  # (T, batch, hidden)
            weights = self.gl_weights[:len(recent)].flip(0)  # (T,)
            memory_term = torch.sum(
                hist_tensor * weights.view(-1, 1, 1), dim=0
            )
            h_new = h_new + memory_term * 0.1  # soft memory injection

        return h_new