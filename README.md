# NumPy Machine Learning Framework
## Technical design and implementation guide

> Status: proposed architecture, not an audit of existing code. The supplied screenshot shows filenames only. All classes, signatures and behavior below are recommended contracts to implement or reconcile with existing code. The package is renamed to `framework` to satisfy O1. Notebook names are recommendations.

## 1. Scope

Build a reusable NumPy-based MLP framework for classification, with gesture recognition as one application. Keep dataset-specific preprocessing outside the framework. Implement forward propagation, backpropagation, parameter initialization, optimization, evaluation and persistence using only approved libraries and custom NumPy ML implementations. Python 3.14.7 is required by the course.

## 2. Directory structure

```text
Assigned GitLab group/
├── framework/                 # Dedicated installable repository (O1)
│   ├── framework/
│   │   ├── __init__.py
│   │   ├── module.py
│   │   ├── initializers.py
│   │   ├── layers.py
│   │   ├── losses.py
│   │   ├── metrics.py
│   │   ├── optim.py
│   │   ├── model.py
│   │   ├── serialization.py
│   │   ├── pca.py             # O2, if selected
│   │   └── visualization.py   # O1.1, if selected
│   ├── examples/mnist.ipynb
│   ├── tests/
│   ├── pyproject.toml
│   ├── requirements.txt
│   └── README.md
├── gesture_detection/
│   ├── data/
│   ├── data_pipline.ipynb
│   ├── train.ipynb
│   ├── test.ipynb
│   ├── preprocessing.py
│   ├── inference.py
│   ├── artifacts/
│   ├── slideshow/control_slideshow.py
│   ├── performance_evaluation/log_emitted_events_to_csv.py
│   ├── requirements.txt
│   └── README.md
└── orga/
    ├── README.md
    ├── teaser_video/project.mp4
    └── presentation/project.pptx
```

The course explicitly requires both repository and package to be named `framework`.

## 3. Shared conventions

| Object | Shape / type |
|---|---|
| Input X | `(B, D)` float array |
| Dense weights W | `(D, H)` float array |
| Bias b | `(H,)` float array |
| Layer output | `(B, H)` |
| Logits | `(B, C)` |
| Multiclass targets | `(B,)` integer class IDs |
| Parameter gradients | Same shape as associated parameter |
| Loss | Scalar mean over batch (and output elements for MSE/BCE) |

B = batch size, D = input dimension, H = layer width, C = number of classes. Use `np.random.Generator` with a configurable seed. Accumulate gradients through the reverse layer order, not through file imports. Loss backward performs mean reduction scaling; layers must not divide by batch size again. Every training batch clears gradients before backpropagation. Use float64 for numerical gradient checks and float32 or float64 consistently in training.

## 4. Dependency architecture

```mermaid
flowchart TD
  N[train.ipynb / main.py] --> M[model.py]
  T[test.ipynb] --> M
  M --> L[layers.py]
  M --> F[losses.py]
  M --> O[optim.py]
  M --> E[metrics.py]
  L --> B[module.py]
  L --> I[initializers.py]
  O --> B
  S[serialization.py] --> M
  P[data_pipline.ipynb] --> D[(Processed data)]
  D --> N
  D --> T
```

`module.py` is the lowest-level contract. `model.py` orchestrates independent components rather than implementing their mathematics again. Avoid importing `model.py` from layers, losses or optimizers. Serialization may import the model; the model need not import serialization.

## 5. File-by-file specification

### 5.1 `module.py` — foundational abstractions

| Class / method | Responsibility |
|---|---|
| `Parameter(data)` | Owns trainable NumPy array `data` and same-shaped `grad` |
| `Parameter.zero_grad()` | Fill gradient with zeros in place |
| `Module.__init__()` | Initialize `training=True` |
| `Module.forward(x)` | Abstract forward transformation |
| `Module.backward(grad_output)` | Abstract input-gradient computation |
| `Module.__call__(x)` | Delegate to `forward(x)` |
| `Module.parameters()` | Return list of trainable Parameter objects; default empty |
| `Module.zero_grad()` | Clear gradients for all parameters |
| `Module.train()` / `Module.eval()` | Set training/evaluation mode |

Use abstract base classes or raise `NotImplementedError` for forward/backward. A layer caches its input only as needed for backward. The model propagates training mode to its constituent layers. Keep parameter objects stable so Adam and Momentum can associate optimizer state with them.

### 5.2 `initializers.py` — initial parameter values

| Function | Contract |
|---|---|
| `zeros(shape)` | Return zeros, typically for biases |
| `ones(shape)` | Return ones |
| `normal(shape, mean=0, std=0.01, rng=None)` | Gaussian random array |
| `uniform(shape, low=-0.05, high=0.05, rng=None)` | Uniform random array |
| `xavier_uniform(fan_in, fan_out, rng=None)` | Uniform bounds ±sqrt(6/(fan_in+fan_out)) |
| `xavier_normal(fan_in, fan_out, rng=None)` | Std sqrt(2/(fan_in+fan_out)) |
| `he_normal(fan_in, fan_out, rng=None)` | Std sqrt(2/fan_in) |
| `he_uniform(fan_in, fan_out, rng=None)` | Uniform bounds ±sqrt(6/fan_in) |

All weight functions return shape `(fan_in, fan_out)`. Use He initialization with ReLU and Xavier with Tanh or Sigmoid as reasonable defaults. Validate positive dimensions. Resolve initializer names in `Dense` or via a small registry.

### 5.3 `layers.py` — neural network transformations

All layers inherit `Module` and implement `forward`, `backward`, `parameters` (if trainable).

| Class / constructor | Forward | Backward (incoming gradient G) |
|---|---|---|
| `Dense(in_features, out_features, initializer="xavier_uniform", rng=None)` | `X @ W + b` | `dW = X.T @ G`; `db = G.sum(axis=0)`; `dX = G @ W.T` |
| `ReLU()` | `maximum(0, X)` | `G * (X > 0)` |
| `LeakyReLU(alpha=0.01)` | `where(X > 0, X, alpha*X)` | `G * where(X > 0, 1, alpha)` |
| `Sigmoid()` | Stable sigmoid | `G * Y * (1-Y)` |
| `Tanh()` | `tanh(X)` | `G * (1-Y**2)` |
| `Softmax()` | Stable row-wise softmax | `Y * (G - sum(G*Y, axis=1, keepdims=True))` |
| `Dropout(p=0.5, rng=None)` (optional) | In training: inverted dropout mask; evaluation: identity | Multiply by cached scaled mask in training |

`Dense.parameters()` returns `[self.weight, self.bias]`. Cache input in Dense and activation values/masks in activation layers. Store gradients in the relevant `Parameter.grad` arrays. For sigmoid avoid overflow with a piecewise stable implementation. Softmax subtracts row maximum before exponentiation. Do not construct a full softmax Jacobian.

For standard multiclass training, **do not append Softmax** when using cross-entropy with logits. Softmax is still useful as a standalone layer or for inference probabilities.

### 5.4 `losses.py` — scalar objective and starting gradient

| Class / method | Responsibility |
|---|---|
| `Loss.forward(pred, target)` | Calculate scalar loss; cache required values |
| `Loss.backward()` | Return derivative with respect to prediction |
| `Loss.__call__(pred, target)` | Delegate to forward |
| `MSELoss` | Mean squared error; gradient `2*(pred-target)/pred.size` |
| `HuberLoss(delta=1.0)` | Quadratic error near zero, linear outside delta; mean reduction |
| `BCEWithLogitsLoss` | Stable binary cross-entropy from logits; gradient `(sigmoid(z)-y)/z.size` |
| `CrossEntropyLoss` | Stable multiclass cross-entropy directly from logits |

Cross-entropy implementation: let `Z` be logits and `y` integer class IDs. Compute `log_probs = Z - logsumexp(Z, axis=1, keepdims=True)` using max subtraction. Loss = `-log_probs[np.arange(B), y].mean()`. Gradient = `softmax(Z)` with 1 subtracted at each true class index, then divide by B. Copy probabilities before modifying them. Validate target ranges and shapes. For BCE use `max(z,0)-z*y+log1p(exp(-abs(z)))`. For Huber use gradient `clip(pred-target,-delta,delta)/pred.size`.

If a probability-based BCE or categorical CE is needed, implement separately and document its input contract. Never apply probability-based CE and logits-based CE interchangeably.

### 5.5 `metrics.py` — evaluation only

| Function | Responsibility |
|---|---|
| `accuracy(y_true, y_pred)` | Fraction of correct class IDs |
| `confusion_matrix(y_true, y_pred, num_classes)` | Rows true classes, columns predicted classes |
| `precision_score(y_true, y_pred, num_classes, average="macro")` | TP/(TP+FP) |
| `recall_score(y_true, y_pred, num_classes, average="macro")` | TP/(TP+FN) |
| `f1_score(y_true, y_pred, num_classes, average="macro")` | Harmonic mean of per-class precision and recall |
| `classification_report(y_true, y_pred, num_classes)` | Per-class precision, recall, F1, support and aggregate results |

Metrics accept predicted class IDs, not logits. Convert logits in `model.predict()`. Use zero for undefined class metrics; include all configured classes in macro averages. Micro averages aggregate counts first; weighted averages use class support. Compute metrics over the full dataset, not the unweighted average of per-batch F1 values. Metrics are not differentiable training objectives.

### 5.6 `optim.py` — parameter updates

| Class / method | Responsibility |
|---|---|
| `Optimizer(params, lr)` | Store stable list of Parameter objects and learning rate |
| `Optimizer.zero_grad()` | Clear gradients |
| `Optimizer.step()` | Abstract parameter update |
| `SGD(params, lr=0.01)` | `p.data -= lr * p.grad` |
| `Momentum(params, lr=0.01, momentum=0.9)` | Maintain velocity `v = momentum*v + grad`; update `p -= lr*v` |
| `Adam(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)` | Maintain first/second moments, bias correction and timestep |

Adam: `m=beta1*m+(1-beta1)*g`, `v=beta2*v+(1-beta2)*g**2`; `m_hat=m/(1-beta1**t)`, `v_hat=v/(1-beta2**t)`; `p -= lr*m_hat/(sqrt(v_hat)+eps)`. Increment timestep once per optimizer step, not per parameter. State arrays are initialized with zeros and match parameter shapes. Optional later: `state_dict`, `load_state_dict`, gradient clipping and weight decay. Optimizers must not compute the gradients themselves.

### 5.7 `model.py` — user-facing Sequential API

| Class / method | Responsibility |
|---|---|
| `Sequential(layers=None)` | Ordered list of layers |
| `add(layer)` | Append before compile; recompile after architecture changes |
| `parameters()` | Flatten trainable parameters from layers |
| `forward(x)` / `__call__(x)` | Apply layers in order |
| `backward(grad)` | Apply layer backward in reverse order |
| `train()` / `eval()` | Propagate mode to layers |
| `compile(optimizer, loss, metrics=None)` | Register training configuration |
| `fit(X, y, epochs=20, batch_size=32, validation_data=None, shuffle=True, seed=None)` | Mini-batch training; return history dictionary |
| `evaluate(X, y, batch_size=256)` | Dataset loss and configured metrics, without parameter updates |
| `predict_logits(X, batch_size=256)` | Batched raw model outputs in evaluation mode |
| `predict_proba(X, batch_size=256)` | Stable softmax for multiclass logits; sigmoid for binary logits |
| `predict(X, batch_size=256)` | Class IDs: argmax for multiclass; threshold 0.5 for binary probability |
| `summary()` | Layer configuration and trainable parameter counts |
| `state_dict()` / `load_state_dict(state)` | Named arrays; validate keys and shapes |

Use `optimizer = Adam(model.parameters())` after all layers are added. `compile` should validate that the optimizer references the current parameters. `fit` must restore training mode after validation. `evaluate` and prediction may restore the previous mode after completing. Use a weighted average of batch losses for unequal batch sizes. History keys: `loss`, `accuracy`, `val_loss`, `val_accuracy` (or configured metric names). Validation is optional and separate from the final test set.

Training pseudocode:

```python
for epoch in range(epochs):
    model.train()
    for X_batch, y_batch in batches(X, y):
        optimizer.zero_grad()
        logits = model.forward(X_batch)
        batch_loss = loss.forward(logits, y_batch)
        grad = loss.backward()
        model.backward(grad)
        optimizer.step()
    # Record training and optional validation metrics.
```

Possible private helpers: `_iter_batches`, `_validate_data`, `_run_epoch`, `_compute_metrics`. Keep these inside model.py unless complexity justifies separate modules.

### 5.8 `serialization.py` — reproducible persistence

| Function | Responsibility |
|---|---|
| `save_model(model, path)` | Store architecture configuration and parameter arrays |
| `load_model(path)` | Rebuild supported layers and restore arrays |
| `save_weights(model, path)` | Save parameter arrays only |
| `load_weights(model, path)` | Load arrays into an existing compatible model |
| `_layer_to_config(layer)` | Convert supported layer to serializable metadata |
| `_layer_from_config(config)` | Rebuild from a fixed registry of supported types |

Prefer JSON metadata + NPZ arrays, no arbitrary executable objects. Example keys: `layers.0.weight`, `layers.0.bias`. Use `np.load(..., allow_pickle=False)`. Save format version, layer settings, shapes and dtype; reject unsupported version/types and mismatched shapes. Load weights in place (`parameter.data[...] = saved_array`) so references remain valid. Optimizer state is optional and needed only for exact training resumption. Application preprocessing configuration and class mapping belong in separate artifacts.

### 5.9 `__init__.py` — public imports

Re-export the intended public classes: `Sequential`, `Dense`, activations, loss classes and optimizers. Expose metric functions if desired. Define `__all__` and optional `__version__`. Avoid creating models, loading datasets or training during imports.

```python
from .model import Sequential
from .layers import Dense, ReLU, Tanh, Sigmoid, LeakyReLU, Softmax
from .losses import CrossEntropyLoss, BCEWithLogitsLoss, MSELoss
from .optim import SGD, Momentum, Adam
from .serialization import save_model, load_model
```

## 6. Application files and notebooks

### `data/`

Recommended subdirectories: `raw/`, `processed/`, and optionally `artifacts/`. Keep raw recordings and labels unchanged. Processed data may contain `X_train`, `X_val`, `X_test` and corresponding labels, class mapping and preprocessing metadata. Avoid committing large or personal video data without authorization.

### `data_pipline.ipynb`

Suggested cells / helper functions (gesture-specific examples, not mandatory for the generic framework):

| Function | Purpose |
|---|---|
| `load_landmarks(path)` | Read pose/hand feature CSV |
| `load_annotations(path)` | Read annotation intervals and labels |
| `align_annotations(frames, annotations)` | Align timestamps and labels |
| `clean_landmarks(df)` | Handle missing points and low-confidence observations |
| `resample_sequence(df, target_fps)` | Consistent temporal sampling |
| `create_windows(sequence, labels, window_size, stride)` | Build fixed-size examples |
| `extract_features(windows)` | Flatten coordinates or compute temporal features |
| `split_dataset(X, y, groups, seed)` | Group-aware train/validation/test split |
| `fit_scaler(X_train)` / `transform_features(X, scaler)` | Fit on training only; transform all splits |
| `save_dataset(...)` | Persist arrays and metadata |

Split by participant or recording before generating overlapping windows, or enforce that every window from a source recording stays in one split. Fit clipping, scaling, PCA and other learned transforms only on training data. Store the preprocessing configuration for deployment. If repeated code grows, extract a project-level preprocessing module outside `framework`.

### `train.ipynb`

1. Import framework, set seed, load processed training and validation arrays.
2. Define input dimension and number of classes from metadata.
3. Build and compile model; print summary.
4. Train using chosen batch size, learning rate and epochs.
5. Plot train/validation learning curves; choose configuration using validation only.
6. Save selected model, history, configuration and preprocessing version.

### `test.ipynb`

Load the saved model and held-out test data. Evaluate accuracy, macro-F1, per-class results and confusion matrix. Plot misclassifications and inference latency if relevant. Do not fit transforms or tune hyperparameters on test data. This notebook is application evaluation, not a substitute for unit tests.

### `main.py`

Optional entry point for running the application or a reproducible CLI. Suggested functions: `parse_args()`, `main()`, optionally `run_inference(model, input_data)`. Use `if __name__ == "__main__": main()`. Keep framework mathematics out of this file; avoid duplicating notebook training code unless extracting shared helpers.

### `README.md`, `requirements.txt`, `.gitignore`

README: project purpose, setup, example API, dataset preparation, training, testing, reproduction instructions and contributor notes. Requirements: NumPy for framework; notebook, pandas, matplotlib and other application dependencies as actually used. Pin versions after verifying the environment. `.gitignore`: `.venv/`, `.idea/` (if not sharing settings), `__pycache__/`, `.ipynb_checkpoints/`, generated model/data artifacts as appropriate. Do not ignore source code or required small reproducibility assets.

## 7. Example public API (proposed)

```python
import numpy as np
from framework import Sequential, Dense, ReLU, CrossEntropyLoss, Adam
from framework.metrics import accuracy
from framework.serialization import save_model

rng = np.random.default_rng(42)
# X_train, y_train, X_val, y_val and num_classes come from prepared data.
model = Sequential([
    Dense(X_train.shape[1], 128, initializer="he_normal", rng=rng),
    ReLU(),
    Dense(128, 64, initializer="he_normal", rng=rng),
    ReLU(),
    Dense(64, num_classes, rng=rng),
])
model.compile(optimizer=Adam(model.parameters(), lr=1e-3),
              loss=CrossEntropyLoss(), metrics=[accuracy])
history = model.fit(X_train, y_train, epochs=50, batch_size=32,
                    validation_data=(X_val, y_val), seed=42)
print(model.evaluate(X_val, y_val))
save_model(model, "artifacts/gesture_model")
```

Create the output directory before saving, or make `save_model` create it. This example illustrates the target interface; it is not guaranteed to execute against the existing project until the proposed API is implemented.

## 8. End-to-end gradient flow

For a batch of 32 examples, 100 features, 64 hidden units and 4 classes:

```text
FORWARD:  X(32,100) -> Dense(100,64) -> ReLU -> Dense(64,4)
          -> logits(32,4) -> CE -> scalar loss
BACKWARD: CE.backward() -> dLogits(32,4)
          -> Dense2.backward(): dW2(64,4), db2(4,), dH(32,64)
          -> ReLU.backward(): dZ1(32,64)
          -> Dense1.backward(): dW1(100,64), db1(64,), dX(32,100)
UPDATE:   Adam.step() uses gradients attached to all four parameters.
```

The layers do not need to know about the loss or optimizer. They only receive incoming gradients and return gradients for their inputs. The optimizer only reads parameter data and gradients. The model coordinates the entire process.

## 9. Recommended implementation order

- [ ] `module.py`: Parameter and Module contracts.
- [ ] `initializers.py`: initialization and reproducibility.
- [ ] `layers.py`: Dense, ReLU and basic activations; test forward/backward.
- [ ] `losses.py`: stable cross-entropy and MSE first.
- [ ] `optim.py`: SGD, then Momentum and Adam.
- [ ] `metrics.py`: accuracy, confusion matrix, macro-F1.
- [ ] `model.py`: forward/backward, compile, fit, evaluate, predict.
- [ ] `__init__.py`: public imports.
- [ ] Train a tiny synthetic dataset before integrating gesture data.
- [ ] `serialization.py`: save/load round trip.
- [ ] Data pipeline, train and test notebooks.
- [ ] README, reproducible dependencies and final integration.

## 10. Verification and unit tests

Recommended addition: `tests/` with `test_layers.py`, `test_losses.py`, `test_optim.py`, `test_metrics.py`, `test_model.py`, `test_serialization.py`. These are proposed additions, not visible in the screenshot.

| Test | Acceptance criterion |
|---|---|
| Dense shape | Correct forward and backward shapes |
| Numerical gradients | Central difference `(L(w+eps)-L(w-eps))/(2*eps)` agrees with analytic gradients on small float64 inputs away from nondifferentiable points |
| Stable CE | Finite outputs and gradients for large finite logits |
| SGD/Adam | First steps agree with hand-computed updates; Adam timestep increments once per batch |
| Zero gradients | No stale gradients between batches |
| Tiny dataset | Model can overfit a small separable dataset; loss decreases |
| Metrics | Known confusion matrix gives expected accuracy and F1 |
| Evaluation | Does not modify parameters; dropout disabled |
| Serialization | Predictions match before and after reload within tolerance |
| Data leakage | No participant/recording group overlaps between splits; scaler fit on training only |

Use deterministic synthetic data and `np.testing.assert_allclose` with justified tolerances. Gradient-check each component before debugging an entire training run.

## 11. Definition of done

A new contributor can install dependencies, import the package, build a model for an unrelated classification dataset, train it with custom NumPy backpropagation, evaluate it and reload its weights. Gesture-specific data processing remains independent. The final implementation should reconcile this design with the actual code and assignment requirements; optional features should not delay a working minimal MLP.


## 12. Course-specific extensions and integration (WS 2026/27)

Source: supplied course requirements, Machine Learning for User Interfaces. Optional modules below are proposed design choices, not verified existing implementations.

### 12.1 `pca.py` (O2 — up to 5 points)

| API | Responsibility |
|---|---|
| `PCA(n_components)` | Configure dimensionality |
| `fit(X)` | Store training mean; compute centered covariance and eigenvectors using NumPy `eigh`; sort descending |
| `transform(X)` | Project centered samples onto learned components |
| `fit_transform(X)` | Fit then project training data |
| `inverse_transform(Z)` | Reconstruct original feature space |
| `explained_variance_ratio_` | Selected eigenvalues divided by total variance |
| `state_dict()` / `load_state_dict(state)` | Persist learned components and mean |

Use training samples only to fit PCA; apply identical fitted transform during validation and live inference. Compare dimensionality, explained variance, runtime and validation F1 against a no-PCA model. Handle zero total variance explicitly. Document and visualize results in M7.

### 12.2 `visualization.py` (O1.1 — up to 5 points)

| API | Responsibility |
|---|---|
| `save_history(history, path)` | Store epoch-level loss, accuracy and F1 for training and validation as JSON/CSV |
| `load_history(path)` | Restore recorded numerical values |
| `plot_history(history, metric, path)` | Save a learning curve for the requested metric |
| `plot_confusion_matrix(y_true, y_pred, class_names, path)` | Save labeled matrix and underlying counts |
| `compare_histories(histories, metric, path)` | Plot distinguishable curves for multiple named runs |
| `load_runs(paths)` | Load multiple previously saved histories |

Use matplotlib; implement metrics yourself. Save plots and raw data, not just notebook outputs. Demonstrate every function in the framework example and README. Use separate training/validation curves and preserve run configurations.

### 12.3 `optim.py` extension (O3 — up to 5 points)

Implement separate functions `gradient_descent_step(params, lr)`, `momentum_step(params, velocities, lr, momentum)` and `adam_step(params, state, lr, beta1, beta2, eps)`; optimizer classes may delegate to these. Vanilla GD uses the entire training set in each update when comparing full-batch GD; do not silently label mini-batch SGD as full-batch GD. Compare GD, Momentum and Adam on identical splits and comparable configurations, documenting learning curves, F1 and update counts in M7 and README. The course requires two variations beyond vanilla GD.

### 12.4 Packaging and example (O1)

Use an installable source package with `pyproject.toml` (standard packaging backend, verify acceptance and compatibility in WhiteLab; ask lecturers about any unlisted software). Set package name to `framework`, declare NumPy dependency, and document Python 3.14.7. No manual copying or manual build step. In `gesture_detection/requirements.txt`, include `git+https://<assigned-GitLab-host>/<group>/framework.git` (replace placeholders with actual repository URL). Test a fresh virtual environment and pip installation with authorized GitLab access. Keep credentials out of Git.

The executable `examples/mnist.ipynb` must demonstrate configurable number of layers, hidden widths, loss, optimizer, learning rate, batch size and epochs; train on a simple dataset and save a model, then load it and predict previously unseen samples without retraining. Include O1.1 visualization and O2 PCA examples if selected. Do not rely on forbidden ML libraries to load MNIST; use provided data or standard-library/NumPy parsing. README must cover all implemented functionality.

### 12.5 Gesture-specific deployment (M1–M4, M6)

`preprocessing.py`: `load_frames(path)`, `update_window(frame)`, `extract_features(window)`, `transform_features(features, fitted_state)`; train and deployment must use compatible features. Use only present and past frames for online evaluation, including smoothing and missing-value handling. Never use centered smoothing or future interpolation in the evaluation path.

`inference.py`: `load_artifacts(path)`, `predict_frame(frame)`, `reset()`, `EventEmitter.update(label, confidence)`; maintain causal rolling state, confidence threshold and rearming/debouncing logic. Output exactly one event per performed gesture and idle on all other frames. Mandatory labels: `rotate`, `swipe_left`, `swipe_right`, `idle`. Unknown gestures should not generate mandatory events.

`slideshow/control_slideshow.py`: `main()`, `read_camera_frame()`, `extract_landmarks(frame)`, `dispatch_event(event)`; integrate MediaPipe and Reveal.js, show live camera window and slideshow, use one model for mandatory plus all selected optional gestures. Run `python slideshow/control_slideshow.py` from repository root.

`performance_evaluation/log_emitted_events_to_csv.py`: `parse_args()`, `process_csv(input_path, output_name)`, `main()`; preserve one row per frame, append `events` column, create `csv_results` adjacent to input file and write requested output filename there. Run `python performance_evaluation/log_emitted_events_to_csv.py --input_frames_csv="A.csv" --output_csv_name="A_events.csv"`. Must finish within five minutes per file. Separate M3 and M6 models are permitted. Test exact interface with official examples and submission checker.

### 12.6 Submission and compliance checklist

- [ ] All code and comments in English; all relevant resources in assigned GitLab group.
- [ ] `orga/README.md` documents contribution ownership, resource locations and selected optional requirements.
- [ ] Every repository has README; code repositories have requirements.txt.
- [ ] WhiteLab Python exactly 3.14.7; fresh venv and pip installation succeed; official checker passes without modifying it.
- [ ] No PyTorch, TensorFlow, Keras, scikit-learn, SciPy, TensorBoard, scikit-optimize, AutoML or other unapproved ML functionality.
- [ ] M1–M5 fulfilled; M6 and M7 present and functional. Mandatory work and understanding shared by everyone.
- [ ] M5 teaser 1–2 minutes, required chair intro/outro, MP4 with H264 or other MPEG-4 codec, in orga/teaser_video/.
- [ ] M7 PowerPoint in orga/presentation/, covering feature decisions, training metrics, hyperparameter experiments and final architecture; analysis code committed.
- [ ] Selected optional work and comprehension distributed fairly; each optional has at least one member able to explain it.
- [ ] Last main-branch commit before March 4, 2027, 23:59 is final submission. Presentations March 8–19, 2027.

O1 + O1.1 + O2 + O3 offer up to 30 optional points. A three-person master's team has a 50-point optional allowance, so this is not a complete plan for maximum project points. The source does not establish that any optional has already been selected or implemented. The proposed filenames and signatures are design recommendations; the actual checker and existing code must still be inspected and tested.
