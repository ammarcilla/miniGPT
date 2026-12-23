# el gpt, pieza por pieza

import torch
import torch.nn as nn
import torch.nn.functional as F


class Cabeza(nn.Module):
    # una cabeza de atención

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # triangular, para no mirar el futuro (trampa)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        pesos = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5 # raiz de head_size, como en el paper
        pesos = pesos.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        pesos = F.softmax(pesos, dim=-1)
        pesos = self.dropout(pesos)

        return pesos @ v


class AtencionMultiple(nn.Module):
    # varias cabezas y se pegan

    def __init__(self, n_head, head_size, n_embd, block_size, dropout):
        super().__init__()
        self.cabezas = nn.ModuleList(
            [Cabeza(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proyeccion = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        salida = torch.cat([cabeza(x) for cabeza in self.cabezas], dim=-1)
        return self.dropout(self.proyeccion(salida))


class RedFeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), # el 4 es del paper
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.red(x)


class Bloque(nn.Module):
    # atención + feed forward, los "x +" son las conexiones residuales

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.atencion = AtencionMultiple(n_head, n_embd // n_head, n_embd, block_size, dropout)
        self.feed_forward = RedFeedForward(n_embd, dropout)
        self.norm1 = nn.LayerNorm(n_embd)
        self.norm2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.atencion(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.embedding_tokens = nn.Embedding(vocab_size, n_embd) # qué caracter
        self.embedding_posicion = nn.Embedding(block_size, n_embd) # en qué sitio
        self.bloques = nn.Sequential(
            *[Bloque(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.norm_final = nn.LayerNorm(n_embd)
        self.salida = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, objetivos=None):
        B, T = idx.shape
        posiciones = torch.arange(T, device=idx.device)

        x = self.embedding_tokens(idx) + self.embedding_posicion(posiciones)
        x = self.bloques(x)
        x = self.norm_final(x)
        logits = self.salida(x)

        perdida = None
        if objetivos is not None:
            # aplano (B, T, vocab) -> (B*T, vocab) para la cross entropy
            perdida = F.cross_entropy(logits.view(-1, logits.size(-1)), objetivos.view(-1))
        return logits, perdida

    @torch.no_grad()
    def generar(self, idx, max_tokens, temperatura=1.0):
        for _ in range(max_tokens):
            idx_recortado = idx[:, -self.block_size :] # no cabe más contexto
            logits, _ = self(idx_recortado)
            logits = logits[:, -1, :] / temperatura # solo el último
            probabilidades = F.softmax(logits, dim=-1)

            # al azar según las probabilidades (con argmax saldría siempre lo mismo)
            siguiente = torch.multinomial(probabilidades, num_samples=1)
            idx = torch.cat([idx, siguiente], dim=1)
        return idx
