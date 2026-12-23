'''genera texto con un modelo entrenado
python generar.py (coge el último)
python generar.py --modelo prueba1 --prompt "Harry " --tokens 300 --temperatura 0.8
python generar.py --listar
'''
import argparse

import torch

from config import cargar_config, ruta_absoluta
from src.datos import codificar, decodificar
from src.modelo import GPT

parser = argparse.ArgumentParser()
parser.add_argument("--modelo", default=None, help="nombre o ruta del .pt, por defecto el último")
parser.add_argument("--config", default="configs/default.yaml", help="solo para saber la carpeta de modelos")
parser.add_argument("--listar", action="store_true")
parser.add_argument("--prompt", default="Harry ")
parser.add_argument("--tokens", type=int, default=500)
parser.add_argument("--temperatura", type=float, default=1.0, help="<1 más aburrido, >1 más loco")
args = parser.parse_args()

carpeta = ruta_absoluta(cargar_config(ruta_absoluta(args.config)).carpeta_modelos)
modelos = sorted(carpeta.glob("*.pt"), key=lambda p: p.stat().st_mtime) # el último es el más nuevo

if args.listar:
    if not modelos:
        print(f"No hay modelos en {carpeta}")
    for p in modelos:
        print(p.stem)
    raise SystemExit

# qué modelo toca
if args.modelo is None:
    if not modelos:
        raise SystemExit(f"No hay modelos en {carpeta}, primero entrena uno")
    ruta_modelo = modelos[-1]
else:
    ruta_modelo = ruta_absoluta(args.modelo)
    if not ruta_modelo.is_file(): # igual me han pasado solo el nombre
        ruta_modelo = carpeta / f"{args.modelo}.pt"
    if not ruta_modelo.is_file():
        raise SystemExit(f"No encuentro {args.modelo}, mira --listar")
print(f"Modelo: {ruta_modelo.stem}")

device = "cuda" if torch.cuda.is_available() else "cpu"

guardado = torch.load(ruta_modelo, map_location=device, weights_only=True)
caracter_a_numero = guardado["caracter_a_numero"]
numero_a_caracter = {i: c for c, i in caracter_a_numero.items()}

modelo = GPT(**guardado["parametros"]).to(device)
modelo.load_state_dict(guardado["pesos"])
modelo.eval() # ojo, sin esto el dropout sigue activo

# quito los caracteres del prompt que no estén en el libro
prompt = "".join(c for c in args.prompt if c in caracter_a_numero)
if not prompt:
    raise SystemExit("Ningún caracter del prompt está en el vocabulario del libro")

entrada = torch.tensor([codificar(prompt, caracter_a_numero)], device=device)
salida = modelo.generar(entrada, max_tokens=args.tokens, temperatura=args.temperatura)
print(decodificar(salida[0].tolist(), numero_a_caracter))
