# Search & Found — From-Scratch Lost & Found AI + Live Neural Visualizer

A campus Lost & Found matching system whose AI engines are built and trained **from scratch in pure NumPy + Python** (no PyTorch, no TensorFlow, no Scikit-Learn, and no external LLM/embedding APIs), paired with a unified React/TypeScript web app and live neural visualizer.

For the full chronological journey—from learning first principles without coding experience to solving decoys, typos, and gibberish attacks—see [PROCESS_AND_STEPS.md](./PROCESS_AND_STEPS.md).

---

## Architecture Overview

Every Lost & Found pair passes through three dedicated pure-NumPy neural models plus deterministic NLP feature categorization:

```text
Raw Lost & Found Sentences
   │
   ├──▶ Stage 0A: TypoCorrectionNet (128 → 64 tanh → 126 softmax)
   │      Fixes spelling slips (e.g. "bckpck" → "backpack", "lbrry" → "library")
   │      with first-letter, -ise/-ize, and keyboard-distance safety gates
   │
   ├──▶ Stage 0B: ValidityNet (80 → 32 tanh → 1 sigmoid)
   │      Detects keyboard mashes / gibberish ("adfae af a foerfianro g")
   │      and invalid 1–2 letter inputs while allowing real short items ("tv", "pc", "id")
   │
   ├──▶ Stage 1: FeatureEngine (Pure Python)
   │      Extracts head-noun item category (preventing possessive decoys like
   │      "laptop's 8 gb ram" vs "laptop's cover"), TF-IDF + char-3gram description
   │      cosine similarity, colour, location, and chronological time decay
   │      ──▶ Produces 5 normalized inputs [I1, I2, I3, I4, I5] in [0.0, 1.0]
   │
   └──▶ Stage 2: NeuralMatcher (5 → 20 tanh → 1 sigmoid · Adam + BCE Loss)
          Computes match probability (0–100%), input sensitivities (dP/dx),
          hidden neuron logit contributions, and threshold decision (T = 0.55)
```

---

## Verified Model Benchmarks

| Component | Architecture | Dataset | Verified Metrics |
| :--- | :--- | :--- | :--- |
| **NeuralMatcher** (`trained_model.json`) | `5 → 20 (tanh) → 1 (sigmoid)` | `3,000` pairs (`easy`/`moderate`/`hard`) | `98.83%` accuracy (`loss=0.048558`, `prec=99.59%`, `recall=98.07%`) |
| **TypoCorrectionNet** (`trained_typo_model.json`) | `128 → 64 (tanh) → 126 (softmax)` | `3,000` noisy words (`1,000`/tier) | `99.9%` accuracy across `typo_easy`, `typo_moderate`, `typo_hard` |
| **ValidityNet** (`trained_validity_model.json`) | `80 → 32 (tanh) → 1 (sigmoid)` | `3,000` tokens (`1,500` real / `1,500` gib) | `97.8%` train accuracy, `96.2%` validation accuracy |
| **Unit & Integration Suite** (`test_ai_engine.py`) | `unittest` | `15` automated test cases | `15/15` passing (`Ran 15 tests ... OK`) |

---

## Web Application & Two-Interface Design

One single command serves the backend API, all three trained neural networks, and the pre-built React frontend (`frontend/dist/`):

1. **Minimal Intake Interface (`/`)**
   - Pure white background, black typography, brown borders and action boxes.
   - Switch between **Lost Sentence** / **Found Sentence**, add multiple draft reports at once (`+ Add Another Report`), submit to the local store (`reports_store.json`), and jump to the visualizer via **AI Visualizer**.
2. **Live Neural Visualizer (`/visualizer`)**
   - **Above the fold:** Full-screen interactive `5 → 20 → 1` network diagram (`I1`–`I5` inputs, `H1`–`H20` hidden neurons, Sigmoid probability ring). Hover or tap any node to inspect live activations, weights, logit contributions, and `dP/dx` sensitivity.
   - **Expandable Typo Net:** Click the **Typo Net** node to expand the full `128 → 64 → 126` architecture (`G1`–`G8` input feature groups, `H1`–`H64` tanh neurons, Softmax ring, and top class outputs) with live token readings.
   - **Below the fold:** Scrollable **Run Data from Submitted Reports** telemetry (or **Typo Net Output & Contribution** when expanded).

---

## Quick Start

### 1. Prerequisites
- Python `3.10+`
- NumPy (`pip install -r requirements.txt`)

### 2. Run the Unified Web App (Single Command)
```bash
python backend.py --port 8000
```
Open:
- Intake page: `http://127.0.0.1:8000/`
- AI Visualizer: `http://127.0.0.1:8000/visualizer`

### 3. Run Inference From CLI
```bash
python predict.py --lost "i lost my bckpck near lbrry" --found "i found a backpack outside library"
python predict.py --lost "i lost my laptop's 8 gb ram near library" --found "i found a laptop's cover near library"
python predict.py --lost "adfae af a foerfianro g" --found "adfae af a foerfianro g"
```
Add `--json` to output structured neural telemetry JSON.

### 4. Run Unit & Integration Tests
```bash
python test_ai_engine.py
```

---

## Retraining Everything From Scratch

```bash
# 1. Regenerate 3,000 Lost & Found pairs + 3,000 Typo pairs
python generate_dataset.py
python generate_typo_dataset.py

# 2. Train TypoCorrectionNet (128 -> 64 -> 126) & ValidityNet (80 -> 32 -> 1)
python train_typo.py --fresh --easy 1000 --moderate 1000 --hard 1000 --epochs 80
python train_validity.py

# 3. Train main NeuralMatcher (5 -> 20 -> 1) with replay across all 3 tiers
python train.py --fresh --easy 1000 --moderate 1000 --hard 1000 --epochs 200
```

### Rebuilding the Frontend (Optional)
Pre-built static assets are already included in `frontend/dist/`. To modify or rebuild the React + Tailwind frontend:
```bash
cd frontend
npm install
npm run build
```

---

## Project Structure

```text
search-and-found/
├── ai_engine/
│   ├── __init__.py                 # Package exports
│   ├── feature_engine.py           # NLP slot extraction, possessive disambiguation, TF-IDF, similarity
│   ├── neural_net.py               # Pure NumPy 5 -> 20 -> 1 MLP (tanh + sigmoid, Adam, BCE, dP/dx)
│   ├── typo_net.py                 # Pure NumPy 128 -> 64 -> 126 Softmax typo neural net + trace export
│   └── validity_net.py             # Pure NumPy 80 -> 32 -> 1 phonotactic gibberish & length filter
├── data/
│   ├── easy.csv                    # 1,000 balanced easy Lost & Found pairs
│   ├── moderate.csv                # 1,000 balanced moderate pairs (synonyms, missing slots)
│   ├── hard.csv                    # 1,000 balanced hard decoy & time-reversal pairs
│   ├── typo_easy.csv               # 1,000 single-edit keyboard/swap/drop typos
│   ├── typo_moderate.csv           # 1,000 multi-edit & vowel-drop typos
│   ├── typo_hard.csv               # 1,000 heavy 3-step spelling corruptions
│   └── validity_dataset.csv        # 3,000 labeled real words vs gibberish/1–2 char fragments
├── frontend/
│   ├── src/
│   │   ├── api/client.ts           # Backend /api/state & /api/reports client
│   │   ├── components/
│   │   │   ├── LostFoundWorkspace.tsx  # Minimal white/black/brown Lost & Found submission page
│   │   │   ├── NeuralVisualizer.tsx    # Interactive 5 -> 20 -> 1 visualizer + live telemetry
│   │   │   ├── TypoNeuralHero.tsx      # Expandable 128 -> 64 -> 126 Typo Net SVG diagram
│   │   │   └── TypoRunDataSection.tsx  # Single-output & contribution cards for Typo Net
│   │   ├── types/lostFound.ts      # TypeScript telemetry interfaces
│   │   └── App.tsx                 # Single-app router (/ and /visualizer)
│   ├── dist/                       # Production bundle served directly by backend.py
│   └── package.json
├── backend.py                      # Single-command Python HTTP server (static SPA + /api/* inference)
├── generate_dataset.py             # Deterministic 3-tier Lost & Found dataset generator
├── generate_typo_dataset.py        # Deterministic 3-tier QWERTY/vowel/swap typo dataset generator
├── predict.py                      # CLI & API pair evaluation + neuron-by-neuron inspector
├── train.py                        # Curriculum trainer + replay buffer for NeuralMatcher
├── train_typo.py                   # Staged trainer for TypoCorrectionNet
├── train_validity.py               # Generator + trainer for ValidityNet
├── test_ai_engine.py               # Unit & end-to-end verification suite (15 tests)
├── trained_model.json              # Saved weights + IDF vocabulary for NeuralMatcher
├── trained_typo_model.json         # Saved weights + 126 target words for TypoCorrectionNet
├── trained_validity_model.json     # Saved weights + metrics for ValidityNet
├── reports_store.json              # Local JSON persistence for submitted UI reports
├── requirements.txt                # Minimal Python dependency (numpy)
├── PROCESS_AND_STEPS.md            # Full build log, failures fixed, and design decisions
└── README.md
```
