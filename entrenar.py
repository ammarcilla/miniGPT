# entrena y guarda el modelo en modelos/
# python entrenar.py
# python entrenar.py --config configs/rapido.yaml --nombre prueba1

import argparse
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from config import cargar_config, ruta_absoluta
from src.datos import (
    cargar_texto,
    codificar,
    crear_vocabulario,
    dividir_datos,
    obtener_lote,
)
from src.modelo import GPT

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--nombre", default=None, help="nombre del modelo, si no se pone config+fecha")
args = parser.parse_args()

ruta_config = ruta_absoluta(args.config)
cfg = cargar_config(ruta_config)

# sin nombre -> nombre del yaml + fecha, así no se pisan
nombre = args.nombre or f"{ruta_config.stem}_{datetime.now():%Y%m%d_%H%M%S}"
carpeta = ruta_absoluta(cfg.carpeta_modelos)
ruta_modelo = carpeta / f"{nombre}.pt"
if ruta_modelo.exists():
    raise SystemExit(f"{ruta_modelo} ya existe, pon otro --nombre")

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(cfg.semilla)
print(f"Usando: {device} | config: {ruta_config.name}")

# datos
texto = cargar_texto(ruta_absoluta(cfg.ruta_libro))
caracter_a_numero, numero_a_caracter = crear_vocabulario(texto)
datos = torch.tensor(codificar(texto, caracter_a_numero), dtype=torch.long)
datos_train, datos_val = dividir_datos(datos)
print(f"Texto: {len(texto)} caracteres | vocabulario: {len(caracter_a_numero)} distintos")

# modelo
parametros = {
    "vocab_size": len(caracter_a_numero),
    "block_size": cfg.block_size,
    "n_embd": cfg.n_embd,
    "n_head": cfg.n_head,
    "n_layer": cfg.n_layer,
    "dropout": cfg.dropout,
}
modelo = GPT(**parametros).to(device)
print(f"Parámetros: {sum(p.numel() for p in modelo.parameters()) / 1e6:.2f} M")

optimizador = torch.optim.Adam(modelo.parameters(), lr=cfg.learning_rate)


@torch.no_grad()
def medir_perdida():
    modelo.eval() # sin dropout
    resultado = {}
    for nombre_set, d in (("train", datos_train), ("val", datos_val)):
        perdidas = []
        for _ in range(cfg.eval_iters): # con un solo lote sale muy ruidoso
            x, y = obtener_lote(d, cfg.batch_size, cfg.block_size, device)
            _, perdida = modelo(x, y)
            perdidas.append(perdida.item())
        resultado[nombre_set] = sum(perdidas) / len(perdidas)
    modelo.train()
    return resultado


# entrenamiento
for paso in range(cfg.max_iters + 1):
    if paso % cfg.eval_interval == 0:
        p = medir_perdida()
        print(f"paso {paso:5d} | train {p['train']:.3f} | val {p['val']:.3f}")

    if paso == cfg.max_iters:
        break

    x, y = obtener_lote(datos_train, cfg.batch_size, cfg.block_size, device)
    _, perdida = modelo(x, y)
    optimizador.zero_grad()
    perdida.backward()
    optimizador.step()

# guardo todo junto: pesos, vocabulario (sin él no se puede decodificar), config y la loss
carpeta.mkdir(parents=True, exist_ok=True)
torch.save(
    {
        "pesos": modelo.state_dict(),
        "caracter_a_numero": caracter_a_numero,
        "parametros": parametros,
        "config": asdict(cfg),
        "perdida_final": p,
    },
    ruta_modelo,
)
shutil.copy(ruta_config, carpeta / f"{nombre}.yaml") # y el yaml al lado
print(f"Guardado en {ruta_modelo}")
