# miniGPT

Mini GPT that learns to write character by character by imitating a book.

```
GPT_simple/
├── config.py       # reads the yaml files
├── configs/        # one yaml per experiment (default.yaml, rapido.yaml)
├── entrenar.py     # trains and saves the model in modelos/
├── generar.py      # generates text with a saved model
├── src/            # datos.py and modelo.py
├── libros/         # libro.txt
├── modelos/        # trained models (.pt) + a copy of the yaml
└── requirements.txt
```

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Installs PyTorch with CUDA. To check that it sees the GPU: `python -c "import torch; print(torch.cuda.is_available())"`

## Data

The training text is not included in the repo (it is copyrighted). Put any plain UTF-8 text in
`libros/libro.txt`, or change `ruta_libro` in the yaml. For example, the first Harry Potter book
used in the course:

```powershell
curl -o libros/libro.txt https://raw.githubusercontent.com/vischia/nlp_datasets/refs/heads/master/texts/JKRowling_HarryPotter1_SorcerersStone.txt
```

## Usage

```powershell
python entrenar.py                                          # uses configs/default.yaml
python entrenar.py --config configs/rapido.yaml --nombre prueba1
python generar.py --listar                                  # lists the saved models
python generar.py --prompt "Harry " --tokens 300            # latest model
python generar.py --modelo prueba1 --temperatura 0.8
```

To try other parameters, copy `configs/default.yaml`, change whatever you want and pass it with
`--config`. The yaml only needs the values that change.
