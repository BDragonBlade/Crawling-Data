import torch
import torch.nn as nn

class CustomGRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(CustomGRUCell, self).__init__()
        self.hidden_dim = hidden_dim

        self.w_ir = nn.Linear(input_dim, hidden_dim)
        self.w_iz = nn.Linear(input_dim, hidden_dim)
        self.w_in = nn.Linear(input_dim, hidden_dim)

        self.w_hr = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_hz = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_hn = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x, h):
        r = torch.sigmoid(self.w_ir(x) + self.w_hr(h))
        z = torch.sigmoid(self.w_iz(x) + self.w_hz(h))
        n = torch.tanh(self.w_in(x) + r * self.w_hn(h))
        return (1 - z) * n + z * h


class CustomGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers):
        super(CustomGRU, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.gru_cells = nn.ModuleList(
            [CustomGRUCell(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)]
        )

    def forward(self, x, hx=None):
        batch_size, seq_len, _ = x.size()
        if hx is None:
            hx = x.new_zeros(self.num_layers, batch_size, self.hidden_dim)

        h = [hx[layer] for layer in range(self.num_layers)]
        outputs = []

        for t in range(seq_len):
            inp = x[:, t, :]
            for layer in range(self.num_layers):
                h[layer] = self.gru_cells[layer](inp, h[layer])
                inp = h[layer]
            outputs.append(h[-1].unsqueeze(1))

        out = torch.cat(outputs, dim=1)
        hidden = torch.stack(h, dim=0)
        return out, hidden