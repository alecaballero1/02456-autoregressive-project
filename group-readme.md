# File overview

Paths relative to `src/protgen/`

| Phase | Models | Training | Generation | Helpers |
|---|---|---|---|---|
| 1 MLP | `models/mlp.ipynb`, `models/mlp_updated.ipynb` | | | — |
| 1 RNN | `models/rnn/gru.py`, `models/rnn/lstm.py` | `training/gru_train.py`, `training/lstm_train.py` | `generation/gru_generate.py`, `generation/lstm_generate.py` | `helpers/gru_constants.py`, `helpers/gru_evaluate.py` |
| 2 Classifier guidance | Phase 1 RNN + `models/classifier/classifier.py` | `training/classifier_train.py` | `generation/classifier_guided_generate.py` | `helpers/classifier_constants.py`, `helpers/classifier_evaluate.py` |
| 3 Classifier free guidance | `models/rnn/conditioned_gru.py` | `training/conditioned_gru_train.py` | `generation/classifier_free_generate.py` | `helpers/conditioned_gru_constants.py`, `helpers/conditioned_gru_evaluate.py` |

`helpers/one_hot_encoding.py` is used by the LSTM and classifier code

Results are saved in the results folder. See the docstring of files for how to run. 

Classifier guided is build to accept both lstm and gru, to see how they compare.
Classifier free guidance is based on gru. 

Files for each phase have essentially just been copied across and then given the necessary changes.

Course materials and exercises have been used as inspiration for sevearl points of the code. 