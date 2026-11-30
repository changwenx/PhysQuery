"""Download the architecture resource used before random reinitialization."""
from pathlib import Path
from transformers import GPT2Model

destination = Path(__file__).resolve().parents[1] / 'assets' / 'distilgpt2'
model = GPT2Model.from_pretrained('distilbert/distilgpt2')
model.save_pretrained(destination)
print(destination)
