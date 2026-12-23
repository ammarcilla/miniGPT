# lee el yaml de configs/
# los valores de aquí son los de por defecto, el yaml solo pone lo que cambie

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent # las rutas relativas salen de aquí


@dataclass
class Config:
    # rutas
    ruta_libro: str = "libros/libro.txt"
    carpeta_modelos: str = "modelos"

    # modelo
    block_size: int = 128 # contexto
    n_embd: int = 192 # se tiene que dividir entre n_head!!
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2

    # entrenamiento
    batch_size: int = 64
    learning_rate: float = 3e-4
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 20
    semilla: int = 42


def cargar_config(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        datos = yaml.safe_load(f) or {}

    # por si me equivoco escribiendo alguna clave en el yaml
    validas = {campo.name for campo in fields(Config)}
    raras = set(datos) - validas
    if raras:
        raise ValueError(f"Claves que no existen en {ruta}: {sorted(raras)}. Válidas: {sorted(validas)}")

    cfg = Config(**datos)
    if cfg.n_embd % cfg.n_head != 0:
        raise ValueError(f"n_embd ({cfg.n_embd}) no se divide entre n_head ({cfg.n_head})")
    return cfg


def ruta_absoluta(ruta):
    # relativa -> la cuelgo del proyecto
    ruta = Path(ruta)
    return ruta if ruta.is_absolute() else RAIZ / ruta
