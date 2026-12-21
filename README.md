# JobAI — Hybrid AI Job Recommendation System

An end-to-end job discovery application that matches a candidate's resume with relevant opportunities using content-based ranking, collaborative signals, LLM-assisted resume parsing, and live job search.

The project combines a React interface with a FastAPI backend and an offline feature-generation pipeline. It supports both recommendations from a prepared job dataset and live listings retrieved through JSearch.

> **Project status:** Research / portfolio project. The application is designed to run locally; a public hosted demo is not currently documented.

## Product preview

<!-- Add the two supplied screenshots to these paths in the repository. -->
| Application interface | Recommendation architecture |
|---|---|
| ![JobAI application interface](docs/images/jobai-dashboard.webp) | ![Recommendation architecture](docs/images/recommendation-architecture.webp) |<img width="1600" height="894" alt="IMG-20260422-WA0034" src="https://github.com/user-attachments/assets/ac073d8c-58b0-499f-b972-e8b503aec15b" />
<img width="1088" height="926" alt="image_b2fb3276-d0f1-43a1-a8e8-903e3c04c221" src="https://github.com/user-attachments/assets/9bc084b3-715c-4c19-b0af-f3b8c8aad397" />


The interface lets a user provide resume text or upload a PDF, switch between recommendation modes, search live jobs by keyword and location, and save or apply to listings.

## What it does

- **Resume-based matching:** compares resume content with job titles, skills, and descriptions.
- **Hybrid content ranking:** combines Sentence-BERT semantic similarity, TF-IDF similarity, skill overlap, and experience alignment.
- **Collaborative recommendations:** uses click, save, and apply interactions to estimate job preferences from similar job interactions.
- **Hybrid recommendations:** combines normalized content-based and collaborative scores.
- **LLM-assisted parsing and explanations:** uses Gemini 2.5 Flash to extract structured resume details and explain why a job may match.
- **Live job search:** fetches current listings through the JSearch API and ranks the returned results against the resume.
- **Candidate workflow:** supports registration/login endpoints, saved jobs, pagination, and interaction logging.

## Recommendation modes

| Mode | How it works | When to use it |
|---|---|---|
| Fast | Uses precomputed TF-IDF job vectors and skips resume embedding and skill extraction. | Low-latency initial recommendations. |
| Content | Parses resume details where possible, then applies the content-ranking pipeline. | More detailed resume-to-job matching. |
| Hybrid | Combines content scores with collaborative-filtering scores derived from user interactions. | Personalization when interaction history exists. |
| Real-time | Retrieves jobs from JSearch, computes resume-to-listing similarity, and reranks the returned listings. | Searching live opportunities by role and location. |
| Saved | Retrieves jobs the user has bookmarked. | Revisiting saved opportunities. |

### Content-based scoring

The standard content-ranking function in `src/recommend.py` calculates:

\[
S = 0.60S_{semantic} + 0.20S_{TF-IDF} + 0.15S_{skill} + 0.05S_{experience}
\]

- **Semantic similarity (60%)** — Sentence-BERT embeddings capture contextual similarity beyond exact keyword overlap.
- **TF-IDF similarity (20%)** — preserves lexical relevance for specific tools, technologies, and role terms.
- **Skill overlap (15%)** — compares extracted resume and job skills using exact and semantic matching.
- **Experience alignment (5%)** — provides a smaller signal based on candidate and role experience.

The fast endpoint deliberately skips resume embedding and skill extraction for speed; it therefore falls back to TF-IDF similarity rather than running the full weighted scoring path.

### Collaborative and hybrid ranking

Interaction events are weighted as follows:

| Interaction | Weight |
|---|---:|
| Click | 1 |
| Save | 2 |
| Apply | 3 |

The collaborative component builds a user–job interaction matrix and computes item-item cosine similarity. The hybrid path normalizes content and collaborative scores, then combines them:

\[
S_{hybrid} = 0.60S_{content} + 0.40S_{collaborative}
\]

When a user has no interaction history, collaborative recommendations may be empty and the hybrid result has limited personalization.

### Real-time ranking

The real-time endpoint retrieves listings from JSearch, converts job descriptions into TF-IDF and Sentence-BERT representations, and ranks the returned listings against the resume. Its final ranking uses a separate 70% semantic / 30% TF-IDF combination, then scales scores relative to the highest result in that response. These displayed percentages are relative ranking scores, not calibrated probabilities of getting a job.

## Architecture

1. **Input:** resume text / uploaded resume, selected recommendation mode, or live-search keyword and location.
2. **Preprocessing:** normalize resume and job text and prepare structured candidate information.
3. **Feature retrieval:** load precomputed TF-IDF vectors, Sentence-BERT job embeddings, and job metadata.
4. **Ranking:** apply the selected fast, content, collaborative, hybrid, or real-time ranking path.
5. **LLM assistance:** Gemini can parse resume fields and generate structured match explanations.
6. **Output:** return ranked job cards with match scores, job details, and available actions.

### Offline preparation vs. online inference

The `train.py` script prepares artifacts before the API serves recommendations. It reads the job dataset, fits a TF-IDF vectorizer, generates Sentence-BERT embeddings in batches, and saves the vectorizer, vectors, and job metadata under `artifacts/`. The API loads these artifacts at startup.

This keeps the main dataset vectorization work out of each recommendation request. The resume embedding is still computed at request time for the full content and real-time paths.

## Technology stack

| Layer | Tools |
|---|---|
| Frontend | React, Vite, Tailwind CSS, Axios, Lucide |
| API | Python, FastAPI, Pydantic |
| NLP / ML | Sentence-Transformers, scikit-learn, NLTK, spaCy |
| LLM | Google Gemini 2.5 Flash via Google Gen AI SDK |
| Data processing | Pandas, NumPy, SciPy, Joblib |
| Live listings | JSearch API via RapidAPI |
| Authentication | OAuth2 bearer tokens, password hashing, JWT |

## Repository structure

```text
.
├── api.py                  # FastAPI application and recommendation endpoints
├── train.py                # Offline TF-IDF / Sentence-BERT artifact generation
├── requirements.txt
├── src/
│   ├── recommend.py        # Content-based hybrid scoring
│   ├── vectorize.py        # TF-IDF / Sentence-BERT utilities
│   ├── preprocess.py       # Text preprocessing and skill extraction
│   ├── collaborative.py    # Interaction-based recommendations
│   ├── llm_parser.py       # Gemini resume parsing
│   ├── llm_explainer.py    # Gemini match explanations
│   └── auth.py             # Authentication helpers
├── frontend/
│   ├── package.json
│   └── src/                # React application and UI components
├── data/                   # Local dataset and interaction data (not committed)
└── artifacts/              # Generated model/vector artifacts (not committed)
```

## Run locally

### 1. Clone and install backend dependencies

```bash
git clone https://github.com/doracodes03/Real-Time-AI-Job-Recommender.git
cd Real-Time-AI-Job-Recommender

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Create a local `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep credentials out of source control. If you use JSearch, configure its RapidAPI key through an environment variable in the backend rather than placing it in source code.

### 3. Add the job dataset

Download the dataset used by the project:

[Job Description Dataset — Kaggle](https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset)

Place the CSV at:

```text
data/job_descriptions.csv
```

The training script expects job fields such as `Job Title`, `Job Description`, `Experience`, and a skills column (`skills` or `Skills`). It also uses company and location metadata when available.

### 4. Generate recommendation artifacts

Run this once after adding the dataset:

```bash
python train.py
```

The script creates the `artifacts/` directory containing the TF-IDF vectorizer, TF-IDF job vectors, Sentence-BERT embeddings, and job metadata. The training process can take time and memory because it generates embeddings for the dataset.

### 5. Start the backend

```bash
uvicorn api:app --reload
```

API documentation is available at:

`http://localhost:8000/docs`

Health check:

`http://localhost:8000/health`

### 6. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite in the terminal.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API and loaded model status |
| POST | `/recommend/fast` | Low-latency TF-IDF recommendations |
| POST | `/recommend/content` | Content-based recommendations |
| GET | `/recommend/collaborative/{user_id}` | Collaborative recommendations |
| POST | `/recommend/hybrid/{user_id}` | Combined content + collaborative ranking |
| POST | `/recommend/realtime/{user_id}` | Live JSearch retrieval and ranking |
| POST | `/recommend/explain` | Generate a structured match explanation |
| GET | `/recommend/saved/{user_id}` | Retrieve saved jobs |
| POST | `/interaction` | Log click, save, or apply interaction |
| POST | `/register` | Register a user |
| POST | `/login` | Authenticate and return a bearer token |
| GET | `/users/me` | Retrieve the authenticated user |

Interactive request schemas are available in the FastAPI Swagger UI at `/docs`.

## Evaluation

The repository includes an evaluation helper in `src/evaluate.py` for comparing recommendation approaches using Precision@5 and qualitative examples. The evaluation code expects a job dataframe with the fields used by the evaluator.

Example invocation (from the repository root):

```python
import pandas as pd
from src.evaluate import run_evaluation

jobs_df = pd.read_csv("data/jobs.csv")
run_evaluation(jobs_df)
```

Use a held-out dataset for comparisons and keep the same candidate queries across model variants. Report the evaluation dataset, split strategy, and measured results alongside any performance claims. Do not interpret ranking scores as calibrated probabilities.

## Engineering decisions and limitations

- **Precomputed vectors:** job-side vectors are generated offline to avoid repeatedly embedding the full job catalogue during requests.
- **Chunked embedding generation:** `train.py` processes job descriptions in batches to reduce peak memory usage.
- **Fast-path fallback:** the fast endpoint skips expensive resume embedding and skill extraction. This improves response time but trades away semantic and structured-skill signals.
- **LLM fallback:** resume parsing and explanations have fallback behavior when the Gemini key is missing or LLM output cannot be parsed. Fallback values are not equivalent to a successful LLM parse.
- **Collaborative cold start:** collaborative ranking depends on recorded interactions; new users have little or no behavioral signal.
- **Local persistence:** interaction history is stored in a local CSV file in this implementation, which is suitable for a prototype but not a concurrent production database.
- **Live API dependency:** real-time search depends on JSearch availability, quota, and credentials.

## Security note

Do not commit API keys, tokens, or local `.env` files. Store third-party credentials in environment variables and rotate any credential that has previously been committed to a public repository.

## Future improvements

- Move interaction storage from CSV to a transactional database.
- Add automated tests for ranking, API validation, and LLM fallback behavior.
- Add latency and retrieval-quality benchmarks with reproducible test queries.
- Add configurable timeouts, retries, and caching around external API calls.
- Calibrate recommendation scores before presenting them as percentages.
- Add deployment configuration and a hosted demo with documented operational safeguards.

## Author

**Dorothy Biswas**  
GitHub: [@doracodes03](https://github.com/doracodes03)

---

*Built to explore explainable, personalized, and latency-aware AI job recommendations.*
