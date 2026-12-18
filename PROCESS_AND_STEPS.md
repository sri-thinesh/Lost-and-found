# Development Process, Learning Journey & Architectural Decisions

This document logs the complete step-by-step process behind **Search & Found**—from learning AI/ML fundamentals from scratch without writing manual boilerplate, through real bugs discovered during testing, to every architectural decision made in the final repository.

---

## Step 1 — First-Principles ML Foundations (Before Writing the Engine)

Before assembling any neural network, every mathematical building block needed for matching two Lost & Found descriptions (e.g. *"Black water bottle, probably left near the library."* vs. *"Black bottle found outside the library."*) was designed from scratch:

1. **Features & Weights (`Feature` + `Weight` + `Supervised Learning`)**
   - Equal-word counting fails because filler words (`"a"`, `"near"`, `"library"`) dilute rare object words (`"bottle"`, `"charger"`).
   - Matching requires separate measurable signals (*features*) whose importance weights adjust iteratively against known labels (`match = 1` vs `non-match = 0`).
2. **Text to Numbers (`Token` + `TF-IDF` + `Vector` + `Cosine Similarity`)**
   - Clean punctuation stripping and tokenization feed **TF-IDF** (Term Frequency × Inverse Document Frequency), giving higher magnitude to rare distinguishing tokens.
   - Vectors are compared using **Cosine Similarity**: `dot(A, B) / (norm(A) * norm(B))`, explicitly guarded against `0 / 0` when inputs contain only stopwords or punctuation (`ZeroDivisionError` fallback to neutral `0.5` or `0.0`).
3. **Probability, Error & Learning (`Sigmoid` + `BCE Loss` + `Gradient Descent` + `Threshold`)**
   - Raw linear scores squeeze into `[0, 1]` through **Sigmoid** (`1 / (1 + e^-z)`).
   - Binary Cross-Entropy loss measures error against ground truth; backpropagating `p - y` updates weights in the opposite direction of the gradient at a controlled learning rate (`lr`), avoiding oscillation overshoot.
   - Decision threshold (`0.55`) balances **precision** (avoiding false match notifications) and **recall** (not missing genuine matches).

---

## Step 2 — Initial Architecture & Feature/Model Separation

- **Shared Feature Pipeline Rule:** `train.py` (offline curriculum learning) and `predict.py` / `backend.py` (live inference) both import the exact same `FeatureEngine` in [ai_engine/feature_engine.py](./ai_engine/feature_engine.py). Any normalization fix fixes both training and inference simultaneously.
- **5 Input Neurons Chosen:**
  1. `I1` — Item category similarity (`0.0`–`1.0`, `0.5` when missing)
  2. `I2` — Description similarity (`0.65 * tfidf_cosine + 0.35 * char_3gram_cosine`)
  3. `I3` — Colour similarity (`1.0` exact match, family/partial scores, `0.0` mismatch, `0.5` missing)
  4. `I4` — Location similarity (`1.0` exact canonical campus location, token overlap, `0.5` missing)
  5. `I5` — Date/time similarity (`exp(-delta_hours / 72)` chronological decay; harsh penalty when found timestamp precedes lost timestamp)
- **Curriculum Training (`train.py`):** Generated `3,000` labeled pairs (`1,000` `easy.csv`, `1,000` `moderate.csv`, `1,000` `hard.csv`) via [generate_dataset.py](./generate_dataset.py) with balanced `500/500` labels per tier and a replay buffer so harder edge cases build on easy rules without catastrophic forgetting.

---

## Step 3 — Breaking the First Model: The Decoy Trap & Slot Categorization

### The Failure Discovered in Testing
Running live tests on the early `5 -> 10 -> 1` model revealed a severe false positive:
- **Lost:** `"i lost my laptop's 8 gb ram in first floor of library"`
- **Found:** `"i found a laptop's cover in first floor of library"`
- **Result:** `99.78%` match (`I1 = 1.0000`, category extracted as `laptop` on both!).

Additional edge cases exposed missing open-vocabulary support:
- `"i lost a TV's speaker"` vs `"i found a speaker"` (`speaker` missing from closed lookup tables).
- `"i lost a water can"` vs `"i found a bottle of water"` (`can` collided with `sweater`/`wear` substrings or failed semantic grouping).

### Why Simply Adding Neurons Wasn't Enough (Representation Bottleneck)
- The initial hypothesis—expanding hidden neurons from `10` to `50` and feeding thousands more raw sentences—hits a **representation bottleneck**: when `FeatureEngine` labels both inputs `category="laptop"`, the downstream MLP receives the *exact same numbers* (`I1 = 1.0`) for true matches and decoys alike. Contradictory labels on identical input vectors create an irreducible loss floor. Even large pretrained `22.7M`-parameter bi-encoders score shared-topic decoys high when full sentences are compressed independently.
- **Decision Made:**
  1. Expanded the main MLP moderately to **`5 → 20 (tanh) → 1 (sigmoid)`** (`NeuralMatcher` in [ai_engine/neural_net.py](./ai_engine/neural_net.py)) trained to `98.83%` accuracy (`loss=0.048558`, `precision=99.59%`, `recall=98.07%`).
  2. Solved categorization upstream in [ai_engine/feature_engine.py](./ai_engine/feature_engine.py): chained possessive stripping (`"TV's mother board's speaker"` → head noun `"speaker"`, `"laptop's 8 gb ram"` → `"ram"` vs `"laptop's cover"` → `"cover"`), multi-word compound phrases (`"water can"` → `"water bottle"`), open-vocabulary head-noun fallback (`"capacitor"`, `"tv"`, `"lens"`), and word-boundary matching.
  3. **Verified Result:** `"laptop's 8 gb ram"` vs `"laptop's cover"` dropped from `99.78%` down to `0.01%` (`Below Threshold`), while `"camera lens"` vs `"lens"` matched cleanly at `81.41%`.

---

## Step 4 — Dedicated Pre-Feature Typo Neural Network (`TypoCorrectionNet`)

Rather than bloating the 5-input matcher with spelling noise or trusting heuristic string swaps alone, a **separate pure-NumPy neural network** (`128 → 64 tanh → 126 softmax`) was trained before slot extraction ([ai_engine/typo_net.py](./ai_engine/typo_net.py)):

- **128-Dim Encoding Rules:**
  - `96` deterministic CRC32 buckets for character unigrams, weighted boundary bigrams, and trigrams.
  - Normalized `-ise`/`-ize` endings (`polarised` / `polarized`).
  - `26` first-letter one-hot dims (`96..121`, weighted strongly because first letters are rarely mistyped).
  - `6` word-length and ending cues (`122..127`).
- **Safety Gates on Inference (`FeatureEngine.correct_text`):**
  - Requires softmax confidence `>= 0.75` (`max(0.75, confidence_threshold)`).
  - Requires first-letter match (or allowed phonetic pairs).
  - Enforces normalized QWERTY keyboard + Levenshtein distance `<= 0.42` (so opposite-side keyboard substitutions cannot pass).
- **Training (`generate_typo_dataset.py` + `train_typo.py`):** Trained on `3,000` labeled typos (`1,000` per tier: `easy`, `moderate`, `hard`) achieving `99.9%` accuracy on every tier. Repairs real noisy inputs such as `"bckpck"` → `"backpack"` (`99.87%`) and `"lbrry"` → `"library"` (`98.07%`), lifting `"i lost my bckpck near lbrry"` vs `"i found a backpack outside library"` to `93.58%`.

---

## Step 5 — Blocking Identical Gibberish & Short Nonsense (`ValidityNet`)

### The Failure Discovered in Testing
Entering nonsense twice—such as `"sfdi sdifaisdf iganoir"` vs `"sfdi sdifaisdf iganoir"`, `"ab"` vs `"ab"`, or `"adfae af a foerfianro g"` vs `"adfae af a foerfianro g"`—produced `55.71%` (`Notify Promising Match`) because open-noun fallback treated unknown strings symmetrically (`[1.0, 1.0, 0.5, 0.5, 0.5]`). Training the 5-input `NeuralMatcher` directly on `"exact gibberish = 0"` would contradict `"exact unseen real item = 1"`, breaking unseen real items like `"camera lens"`.

### Solution (`ai_engine/validity_net.py` + `train_validity.py`)
- Built a **third small pure-NumPy network** (`80 → 32 tanh → 1 sigmoid`) combining `64` character bigram/trigram buckets with `16` phonotactic fluency cues (vowel ratio, consonant clusters, English bigram ratio, awkward vowel pairs, left-hand/home-row keyboard mash concentration).
- Trained on `3,000` words (`1,500` real campus/English words vs `1,500` keyboard mashes, consonant/vowel soups, and 1–2 char fragments) to `97.8%` train / `96.2%` validation accuracy (`data/validity_dataset.csv`).
- Integrated `FeatureEngine.assess_report_validity` to gate `I1` and `I2` to `0.0` before `NeuralMatcher` whenever reports fail length (`<= 2` chars except `_VALID_2LETTER_ITEMS = {"tv", "pc", "id"}`), contain zero content words, or trigger `ValidityNet`:
  - `"adfae af a foerfianro g"` vs `"adfae af a foerfianro g"` → `0.00%` (`rejected (gibberish / unrecognized nonsense detected)`).
  - `"i lost a black tv"` vs `"i found a black tv"` → `93.63%` (`Notify Promising Match`).

---

## Step 6 — Unified Single-Server Web App & Interactive Visualizer

1. **Separated Concerns in UI:**
   - Removed login walls completely for frictionless local usage.
   - Kept `/` starkly minimal (white background, black typography, brown borders/boxes, Lost/Found toggle, multi-report drafts, and submitted list) with zero AI internals shown upfront.
2. **Dark Interactive AI Visualizer (`/visualizer`):**
   - Full-viewport hero renders the live `5 → 20 → 1` network (`NeuralVisualizer.tsx`); clicking/hovering any node displays its activation, incoming weights, contribution to logit, and `dP/dx` sensitivity.
   - Clicking **Typo Net** expands the full interactive `128 → 64 → 126` diagram (`TypoNeuralHero.tsx`) with `G1`–`G8` feature groups, all `64` tanh neurons (`H1`–`H64`), and the Softmax class outputs, while keeping below-the-fold cards focused cleanly on Typo Net's final output & contribution (`TypoRunDataSection.tsx`).
3. **Single-Command Runtime:** Combined backend API and compiled React bundle (`frontend/dist/`) inside [backend.py](./backend.py) using an exclusive-port `ThreadingHTTPServer` (`ExclusiveHTTPServer` with `allow_reuse_address = False`) so stale background listeners cannot shadow updates.

---

## Step 7 — Verification Summary (Latest Run Before Repo Push)

- `python test_ai_engine.py`: **15/15 unit & integration tests passing** (`OK`), covering feature normalization, zero-division guards, gradient checks, dataset balance, `TypoCorrectionNet` trace telemetry, and `ValidityNet` rejection vs real-item matching.
- `npm run build` (`frontend/`): Clean TypeScript (`tsc -b`) + Vite production bundle build into `frontend/dist/`.
- Playwright End-to-End Browser Verification (Edge, desktop `1280×800` & mobile `390×844`):
  - Verified `/` submission flow, `/visualizer` navigation, live `93.58%` typo repair (`bckpck` → `backpack`), `0.01%` decoy rejection (`ram` vs `cover`), `0.00%` gibberish rejection (`adfae af a foerfianro g`), full `128 → 64 → 126` Typo Net expansion + node readings, and zero horizontal overflow on mobile.
