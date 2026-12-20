# virus_diag

Diagnostic d'infection virale à partir de données cliniques (données fictives), avec
régression logistique et réseau de neurones écrits from scratch avec numpy.

```
python main.py                      # entraînement + évaluation + diagnostic
python -m app.api                   # API HTTP  (POST /diagnose, GET /health)
python -m app.interface_clinique    # interface en ligne de commande
```

## Design patterns utilisés

| Pattern | Où | Rôle |
|---|---|---|
| **Strategy** | `core/optimizer.py`, `core/model.py` | `SGD`/`Adam` sont interchangeables (interface `Optimizer`) ; `LogisticRegression`/`NeuralNetwork` sont interchangeables (interface `BaseModel`). `Trainer`, `Evaluator` et `ClinicalPredictor` ne dépendent que de l'interface. |
| **Template Method** | `BaseModel.fit()` | La boucle d'entraînement par mini-batchs est écrite une seule fois. Chaque modèle fournit seulement `_init_params()`, `_parameters()` et `_gradients()`. |
| **Factory + Registry** | `core/registry.py`, `core/factory.py` | `create_model("neural_network", optimizer={"name": "adam"})` construit un modèle à partir d'un nom. Un nouveau modèle s'ajoute avec `@MODELS.register("nom")`, sans modifier le reste du code. |

`config.py` décrit les expériences ; `main.py` les construit via la Factory.

## Structure

```
core/       modèles, optimiseurs, dataset, factory
pipeline/   Trainer (entraînement) et Evaluator (métriques)
utils/      preprocessing et métriques
app/        ClinicalPredictor, API HTTP, interface clinique
```
