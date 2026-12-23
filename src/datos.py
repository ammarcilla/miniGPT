# leer el texto y preparar datos

import torch


def cargar_texto(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return f.read() # todo el libro de golpe


def crear_vocabulario(texto):
    # cada caracter distinto = un token
    caracteres = sorted(set(texto))
    caracter_a_numero = {c: i for i, c in enumerate(caracteres)}
    numero_a_caracter = {i: c for i, c in enumerate(caracteres)} # al revés, para decodificar
    return caracter_a_numero, numero_a_caracter

def codificar(texto, caracter_a_numero):
    return [caracter_a_numero[c] for c in texto]

def decodificar(numeros, numero_a_caracter):
    return "".join(numero_a_caracter[n] for n in numeros)


def dividir_datos(datos):
    corte = int(0.9 * len(datos)) # 90/10
    return datos[:corte], datos[corte:]


def obtener_lote(datos, batch_size, block_size, device):
    # trozos al azar
    inicios = torch.randint(len(datos) - block_size - 1, (batch_size,))

    x = torch.stack([datos[i : i + block_size] for i in inicios])
    # y = x pero una posición después, lo que hay que adivinar
    y = torch.stack([datos[i + 1 : i + block_size + 1] for i in inicios])
    return x.to(device), y.to(device)
