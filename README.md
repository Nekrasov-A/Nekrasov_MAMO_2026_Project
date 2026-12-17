# Как запустить

Положите `train.csv` и `test.csv` в папку `data/`, затем выполните по очереди:

```bash
python -m venv .venv
```
---
### Выберите одну команду в зависимости от операционной системы:
На Linux:
```bash
source .venv/bin/activate
```
На Windows через gitBash:
```bash
source .venv/Scripts/activate
```
---
### Продолжайте выполнять по очереди:
```bash
pip install -r requirements.txt
```
```bash
python -m src.train
```