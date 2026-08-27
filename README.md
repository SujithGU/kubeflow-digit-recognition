# MNIST Digit Classifier — Versioned Kubeflow Training Pipeline

![Hero banner: MNIST digits flowing through a Kubernetes/Kubeflow/MLflow training pipeline](media/hero_banner.jpeg)

A CNN-based MNIST digit classifier, built to demonstrate a full, reproducible ML
workflow: local experimentation in a notebook, a config-driven training/eval
codebase (Hydra), experiment tracking (MLflow), and a containerized training
pipeline orchestrated by Kubeflow Pipelines on a local Kubernetes cluster
(minikube). The model itself is intentionally simple — a small 2-layer CNN — so
the project's focus is the *pipeline and tooling* around it, not the model
architecture.

---

## Table of contents

- [Setup guide](#setup-guide)
- [What this project is about](#what-this-project-is-about)
- [Tools required](#tools-required)
- [High-level architecture](#high-level-architecture)
- [Running locally with uv](#running-locally-with-uv)
- [How minikube, MLflow, and Kubeflow help](#how-minikube-mlflow-and-kubeflow-help)
- [Running the full pipeline](#running-the-full-pipeline)
- [Troubleshooting guide](#troubleshooting-guide)

---

## Setup guide

Follow these steps in order on a fresh machine. Each is verified against what
this repo actually expects.

### 1. Clone the repo

```bash
git clone https://github.com/SujithGU/kubeflow-digit-recognition.git
cd kubeflow-digit-recognition
```

### 2. Install `uv`

Follow the [official uv install guide](https://docs.astral.sh/uv/getting-started/installation/).
`uv` will automatically download and manage the correct Python version for
this project via the committed `.python-version` file (currently `3.12`) — you
don't need to install Python yourself.

### 3. Install project dependencies

```bash
uv sync --all-extras
```

Use `--all-extras` (not a bare `uv sync`), so you get the notebook tooling
(`jupyter`, `ipykernel`), the pipeline tooling (`kfp`), and the serving extras
(`fastapi`, `uvicorn`, `pillow`) all at once — see
[Troubleshooting](#troubleshooting-guide) for what happens if you skip this.

### 4. Start the MLflow tracking stack

MLflow (experiment tracking) and its Postgres backend run locally via Docker
Compose. Create a `.env` file in the project root (this is intentionally
gitignored — never commit real credentials):

```bash
echo "POSTGRES_PASSWORD=devpass" > .env
```

Then start the stack:

```bash
docker compose up -d
```

Confirm it's up at [http://localhost:5000](http://localhost:5000) — you should
see the MLflow UI with a `Default` experiment.

### 5. Start minikube

```bash
minikube start --driver=docker
```

### 6. Install Kubeflow Pipelines (standalone) on minikube

```bash
export PIPELINE_VERSION=2.4.0
minikube kubectl -- apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
minikube kubectl -- wait --for condition=established --timeout=60s crd/applications.app.k8s.io
minikube kubectl -- apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic-pns?ref=$PIPELINE_VERSION"
```

Give it a few minutes — it's setting up its own Postgres/MySQL, object
storage, and the Argo workflow engine. Check readiness with:

```bash
minikube kubectl -- get pods -n kubeflow
```

All pods should reach `Running`/`1/1` eventually.

### 7. Build the training image and load it into minikube

```bash
docker build -t <your-dockerhub-username>/mnist-digit-classifier:latest .
minikube image load <your-dockerhub-username>/mnist-digit-classifier:latest
```

`minikube image load` puts the image directly into minikube's own image
cache — no registry push required for local development. Update the `image=`
value in `kubepipe/mnist-pipeline.py` (`train_op` and `evaluate_op`) to match
whatever tag you used.

You're set up. See [Running locally with uv](#running-locally-with-uv) to
train/evaluate directly on your machine, or
[Running the full pipeline](#running-the-full-pipeline) to run it through
Kubeflow.

---

## What this project is about

The pipeline trains a small CNN to classify MNIST handwritten digits (0–9),
with the emphasis on making that training process **reproducible and
observable**:

- **`notebook/`** — exploratory data analysis and interactive prototyping
  (dataset visualization, class-balance checks, quick training-loop
  iteration).
- **`src/mnist_classifier/`** — the productionized codebase: `model.py`
  (the CNN), `train.py` / `eval.py` / `promote.py` (Hydra-driven entry
  points), and `helper_utils.py` (shared dataset/plotting utilities).
- **`conf/config.yaml`** — every tunable value (batch size, learning rate,
  epochs, dataset split, MLflow settings, promotion metric) lives here,
  overridable from the command line via [Hydra](https://hydra.cc/) — no
  editing code to try different hyperparameters.
- **MLflow** — every training run logs its parameters, metrics, and the
  trained model itself (registered as a new model version), so results are
  comparable and models are retrievable by run ID later, not just whatever's
  sitting in your local `model/` folder.
- **`kubepipe/`** — a Kubeflow Pipelines definition (`mnist-pipeline.py`,
  compiled to `mnist_pipeline.yaml`) that runs training, evaluation, and
  promotion as three containerized, orchestrated steps on a real Kubernetes
  cluster.

---

## Tools required

| Tool | Purpose |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Python dependency management, virtual env, running scripts |
| Docker / Docker Desktop | Runs the MLflow+Postgres stack and minikube's container driver |
| [minikube](https://minikube.sigs.k8s.io/) | Local single-node Kubernetes cluster |
| `kubectl` (or `minikube kubectl --`) | Talking to the cluster |
| Python 3.12 | Managed automatically by uv via `.python-version` — no manual install needed |
| NVIDIA GPU + driver *(optional)* | Local training is much faster on a CUDA-capable GPU (needs a driver supporting CUDA 12.8+ for recent GPUs); everything also works CPU-only, including inside the pipeline image |

---

## High-level architecture

![Architecture diagram](architecture.svg)

All three pipeline steps run the exact same `mnist_classifier` container
image — only the module entrypoint changes (`train`, `eval`, `promote`) —
and all three talk to the same MLflow server, just from different addresses
(`127.0.0.1:5000` from your host, `host.minikube.internal:5000` from inside
minikube's pods).

`train-op` trains a model, registers it as a new version in MLflow's Model
Registry, and writes its `run_id`/`model_uri` as pipeline outputs.
`evaluate-op` receives those, loads that exact model, scores it against the
test set, and logs the result back onto the same run — no guessing which run
produced which model. `promote-op` runs after that (`.after(evaluate_op)` is
purely an ordering constraint; it has no data dependency on `evaluate-op`'s
outputs) and re-ranks **every** registered version in the Model Registry —
not just the one just trained — by `conf/config.yaml`'s
`promote.tracking_metric` (`val_f1_score` by default), reassigning the
`@champion`/`@challenger` aliases directly on the registry over that same
`host.minikube.internal:5000` connection.

**Champion / challenger, defined:** these are just [MLflow registered model
aliases](https://mlflow.org/docs/latest/model-registry.html#model-registry-workflows) —
plain string tags on a specific version — not a built-in MLflow concept with
special behavior.

- **`champion`** — the registered version currently ranked best on
  `promote.tracking_metric`. This is the one anything downstream (a serving
  step, a notebook, another pipeline) should load by default, via
  `models:/<name>@champion` instead of a hardcoded version number.
- **`challenger`** — the next-best version. Keeping it named separately
  means you always have a concrete "runner-up" to compare against — useful
  once you're deciding whether a newly trained model is actually good enough
  to take over as champion, rather than just looking at one score in
  isolation.

Because both are aliases, not files, "promoting" a model is just re-pointing
a name to a different version — `promote_op` does this on every pipeline
run by re-ranking *all* registered versions from scratch and reassigning
both aliases, rather than only reacting to the newest one.

![MLflow Model Registry showing @champion and @challenger aliases on different versions](media/mlflow-model-registry-aliases.png)

---

## Running locally with uv

Every script is a normal Hydra CLI app — run it directly, override any
`conf/config.yaml` value with `key=value` on the command line.

**Single run, defaults from `conf/config.yaml`:**

```bash
uv run python -m mnist_classifier.train
```

**Single run with overrides** (note: override paths must match the config's
actual nesting, e.g. `training.epochs`, not bare `epochs`):

```bash
uv run python -m mnist_classifier.train training.epochs=5 training.training_sample_percent=0.2
```

**Multirun (sweep over multiple values in one command):**

```bash
uv run python -m mnist_classifier.train --multirun training.epochs=10,30 training.training_sample_percent=0.1,0.8,1.0
```

This launches one run per combination (2 × 3 = 6 runs here), each logged to
MLflow as a separate run. Select several runs in the MLflow UI and use
**Compare** to see how each parameter combination affected the tracked
metric:

![MLflow parallel-coordinates comparison of multiple runs by epochs, training_sample_percent, and val_f1_score](media/mlflow-compare-runs.png)

**Evaluation** works the same way:

```bash
uv run python -m mnist_classifier.eval
```

Without an explicit `mlflow.run_id` override, `eval.py` searches MLflow for
the most recent run matching the current `training.epochs` /
`training.training_sample_percent` — convenient for local/manual use, but
not how the pipeline does it (see below).

**Promotion** re-ranks all registered model versions by the tracked metric
and updates the `champion`/`challenger` aliases:

```bash
uv run python -m mnist_classifier.promote
```

**Notebook:** open `notebook/MNIST_CLASSIFIER_TRAINING.ipynb` and select the
project's own `.venv` interpreter as the kernel. It already has
`%load_ext autoreload` / `%autoreload 2` enabled, so edits to
`mnist_classifier/*.py` are picked up automatically without restarting the
kernel.

---

## How minikube, MLflow, and Kubeflow help

- **MLflow** is the system of record for *what actually happened* in a
  training run — parameters, metrics, and the model artifact itself, all
  queryable later by run ID. Without it, "which model did we deploy" would
  just be whatever file happens to be sitting in a local folder.
- **minikube** gives you a real, if small, Kubernetes cluster running on your
  own machine. It behaves like production Kubernetes (pods, namespaces,
  cluster DNS, container image pulls) without needing a cloud account, so
  you can build and debug a Kubernetes-native pipeline entirely locally.
- **Kubeflow Pipelines** is the orchestrator: it takes the compiled
  `kubepipe/mnist_pipeline.yaml`, runs `train_op`, `evaluate_op`, and
  `promote_op` as separate containers on the cluster in that order,
  automatically wiring the outputs of one step (`mlflow_run_id`,
  `mlflow_model_uri`) into the inputs of the next — the same mechanism that
  would apply on a real cloud Kubernetes cluster, just running on your
  laptop for development.

---

## Running the full pipeline

1. **Compile the pipeline** (regenerates `kubepipe/mnist_pipeline.yaml` from
   `kubepipe/mnist-pipeline.py`):

   ```bash
   uv run python kubepipe/mnist-pipeline.py
   ```

2. **Open the Kubeflow Pipelines UI:**

   ```bash
   minikube kubectl -- port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
   ```

   Then visit [http://localhost:8080](http://localhost:8080).

3. **Upload `kubepipe/mnist_pipeline.yaml`** as a new pipeline (or new
   version of an existing one), and **create a run** — you'll be prompted for
   the pipeline's inputs (`run_name`, `epochs`, `training_sample_percent`).

4. **Watch it run.** `train-op` trains and logs to MLflow; `evaluate-op`
   picks up that exact run's model, scores it on the test set, and logs the
   result back onto the same run; `promote-op` then re-ranks every
   registered model version by that metric and updates the `champion`/
   `challenger` aliases. Check progress either in the KFP UI's run graph or
   back in the MLflow UI at [http://localhost:5000](http://localhost:5000)
   (registered model aliases show up under **Models**).

   ![Kubeflow Pipelines run graph showing train-op, evaluate-op, and promote-op all completed successfully](media/kfp-pipeline-run.png)

---

## Troubleshooting guide

Issues below are ones actually hit and fixed while building this project —
if you're setting this up fresh, you may well run into the same ones.

<details>
<summary><b>uv sync fails: torch has no wheel for the current platform (cp314)</b></summary>

`torch` doesn't ship wheels for every Python version immediately. This repo
pins `.python-version` to `3.12` for exactly this reason — make sure `uv`
picked it up (`uv run python --version` should print `3.12.x`), and re-run
`uv sync`.
</details>

<details>
<summary><b>GPU warning: "sm_XXX is not compatible with the current PyTorch installation"</b></summary>

Your GPU is newer than the installed PyTorch build supports (this happened
with an RTX 50-series/Blackwell GPU needing `sm_120`, which only shipped
starting in PyTorch 2.7). Check `pyproject.toml`'s `torch`/`torchvision`
floors are recent enough for your GPU, then force a re-resolve (a plain
`uv sync` won't upgrade an already-satisfied lock):

```bash
uv lock --upgrade-package torch --upgrade-package torchvision
uv sync --all-extras
```
</details>

<details>
<summary><b>uv sync silently drops jupyter/ipykernel, or the notebook kernel seems "stuck" on import torch</b></summary>

A bare `uv sync` (or running `uv add <package>`, which triggers one
internally) only installs the base dependency set — it drops any optional
extras (`dev`, `pipeline`, `serving`) you're not explicitly requesting, which
silently uninstalls `ipykernel`. The notebook then has no real kernel process
behind it, which looks like it's "hanging" on the first cell but is actually
just disconnected. Fix:

```bash
uv sync --all-extras
```

Also make sure the notebook's selected kernel actually points at this
project's `.venv` interpreter, not a system/conda Python.
</details>

<details>
<summary><b>ModuleNotFoundError: No module named 'mnist_classifier' (locally)</b></summary>

`src/mnist_classifier/` needs an `__init__.py` for the build backend
(hatchling) to recognize it as a package — without it, `uv sync`'s editable
install "succeeds" but installs zero files. If you hit this after adding a
new subpackage, check it has an `__init__.py`, then force a reinstall:

```bash
uv sync --reinstall-package mnist-classifier
```
</details>

<details>
<summary><b>ModuleNotFoundError: No module named 'mnist_classifier' (inside the Docker image)</b></summary>

In the `Dockerfile`, `COPY src ./src` must happen **before**
`RUN pip install --no-cache-dir .` — pip needs the source present on disk to
build and install the package. If these are reordered, the install runs
against an empty directory and produces a broken/empty install, while the
later `COPY` just drops files on disk without registering them as
importable.
</details>

<details>
<summary><b>Hydra: "Primary config directory not found" inside the pipeline container</b></summary>

`@hydra.main(config_path="../../conf", ...)` resolves relative to wherever
the decorated file physically lives on disk. Locally (editable install) that
correctly points back to the project root's `conf/`. Inside the Docker image
(`pip install .`, a non-editable install), the file lives deep in
site-packages instead, so the same relative path resolves to nonsense. Fixed
by passing `--config-path=/app/conf` as a container arg in
`kubepipe/mnist-pipeline.py` (see `train_op`/`evaluate_op`) — this overrides
the decorator's default at runtime and matches where `Dockerfile` actually
places `conf/`.
</details>

<details>
<summary><b>MNIST download fails inside a pod: "Temporary failure in name resolution"</b></summary>

This is a DNS problem, not a code problem, and it's one layer below
Kubernetes — CoreDNS forwards external lookups to the minikube node's
default resolver, and (particularly under Docker Desktop) that resolver can
itself fail to reach the internet. Diagnose from outside any pod:

```bash
minikube ssh -- "nslookup ossci-datasets.s3.amazonaws.com"          # fails if broken
minikube ssh -- "nslookup ossci-datasets.s3.amazonaws.com 8.8.8.8"  # works if the node itself has real internet
```

If the second works but the first doesn't, point CoreDNS at a working
resolver instead of the node's default:

```bash
minikube kubectl -- edit configmap coredns -n kube-system
# change: forward . /etc/resolv.conf
# to:     forward . 8.8.8.8 1.1.1.1
minikube kubectl -- rollout restart deployment coredns -n kube-system
```

Note this edits **live cluster state**, not a file in this repo — it will
not survive `minikube delete` (though it survives a normal `minikube stop`/
`start`).
</details>

<details>
<summary><b>MLflow: "Connection refused" to 127.0.0.1:5000 from inside a pod</b></summary>

Every container has its own private `127.0.0.1` — inside a pod, that address
always means "this pod," never your host machine. The MLflow server runs on
your host via Docker Compose, so pods need a different address to reach it.
minikube provides `host.minikube.internal` for exactly this — the pipeline's
`mlflow.tracking_uri` override uses it instead of `127.0.0.1`. Your local
`uv run` usage keeps using `127.0.0.1:5000` from `conf/config.yaml`
unchanged, since that's genuinely correct when running directly on the host.
</details>

<details>
<summary><b>MLflow: "403 Invalid Host header - possible DNS rebinding attack detected"</b></summary>

MLflow's server validates the HTTP `Host` header against an allowlist
(`--allowed-hosts`), and matches are **exact string comparisons including the
port** unless the entry contains a `*`. `host.minikube.internal` (or even
bare `127.0.0.1`) without a wildcard won't match a real request's
`host:5000` header. Fix in `docker-compose.yaml`'s `mlflow` service command:

```
--allowed-hosts host.minikube.internal:*,localhost:*,127.0.0.1:*
```

Then `docker compose up -d mlflow` to recreate it with the new flag.
</details>

<details>
<summary><b>MlflowException: "Cannot set a deleted experiment as active"</b></summary>

MLflow experiment deletion is a *soft* delete — nothing is actually erased,
it's just hidden from the default view. Restore it:

```bash
mlflow experiments restore --experiment-id <id> --tracking-uri http://127.0.0.1:5000
```

(The `--tracking-uri` flag matters — without it, the CLI defaults to a local
`file:///.../mlruns` store instead of your real server, and reports the
experiment as not found even though it exists.) To make a deletion
permanent and free up the name for reuse, use `mlflow gc` against the
backend store directly, or just pick a different experiment name.
</details>

<details>
<summary><b>Hydra: "Key '...' is not in struct" when overriding config values</b></summary>

Override paths must exactly match `conf/config.yaml`'s nesting. For example,
`training_sample_percent` and `epochs` both live under the `training:`
block, so the override is `training.training_sample_percent=...`, not a bare
`training_sample_percent=...`.
</details>

<details>
<summary><b>promote-op stuck / never completes (ImagePullBackOff)</b></summary>

`promote_op` never actually started — check with:

```bash
minikube kubectl -- get pods -n kubeflow | grep promote
minikube kubectl -- describe pod <promote-op-pod-name> -n kubeflow
```

If the `Events` section shows `ErrImagePull`/`ImagePullBackOff` with
"repository does not exist," it's a typo in the component's `image=` value —
copy-paste it from `train_op`/`evaluate_op` rather than retyping it, and
double check the module path in `command=` uses underscores
(`mnist_classifier.promote`), not hyphens — Python module paths can't
contain hyphens, and `-m mnist-classifier.promote` fails immediately even
once the image pulls. Same goes for `--config-path`: it must be `/app/conf`
(matching the `Dockerfile`'s `COPY conf ./conf`), not `/app/config`.

Separately, if `promote_op` runs in parallel with (or before) `evaluate_op`
instead of after it, check how the dependency is declared in
`mnist-pipeline.py`. `.after()` needs the **task instance** returned by
calling the component, not the bare component function:

```python
# wrong: evaluate_op is the function, not a task
evaluate_op(...)
promote_op().after(evaluate_op)

# right: capture the task instance, then reference it
eval_1 = evaluate_op(...)
promote_op().after(eval_1)
```
</details>

<details>
<summary><b>Notebook edits to helper_utils.py don't take effect</b></summary>

`%load_ext autoreload` only loads the extension — it doesn't turn on
reloading by itself. You also need:

```python
%autoreload 2
```

in the same cell (or a following one), which tells IPython to reload
modules before executing each cell.
</details>
