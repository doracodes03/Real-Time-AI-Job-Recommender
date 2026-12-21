
# JobAI — Hybrid AI Job Recommendation System

An end-to-end AI-powered job recommendation platform that connects candidates with relevant opportunities by combining semantic search, content-based filtering, collaborative filtering, and LLM-assisted resume analysis.

Built using React, FastAPI, Sentence-BERT, scikit-learn, and Google Gemini, JobAI supports personalized recommendations as well as real-time job discovery through the JSearch API.

---

## Application Preview

JobAI provides an interactive interface where candidates can upload their resumes, explore personalized job recommendations, search live opportunities, and save relevant listings.

![JobAI Dashboard](https://github.com/user-attachments/assets/ac073d8c-58b0-499f-b972-e8b503aec15b)

## System Architecture

The recommendation engine supports multiple retrieval and ranking strategies, allowing users to choose between fast recommendations, detailed content-based matching, collaborative recommendations, and real-time job discovery.

![JobAI System Architecture](https://github.com/user-attachments/assets/9bc084b3-715c-4c19-b0af-f3b8c8aad397)

---

## Key Features

- **Resume-Based Recommendations:** Extracts relevant skills, experience, education, and job preferences from candidate resumes.
- **Semantic Job Matching:** Uses Sentence-BERT embeddings to capture contextual similarity between resumes and job descriptions.
- **Hybrid Content Ranking:** Combines semantic similarity, TF-IDF similarity, skill overlap, and experience alignment.
- **Collaborative Filtering:** Learns from user interactions such as clicks, saves, and applications to identify relevant opportunities.
- **LLM-Powered Resume Parsing:** Uses Google Gemini 2.5 Flash to extract structured information from resumes.
- **AI Match Explanations:** Generates explanations highlighting matched skills, missing skills, and improvement suggestions.
- **Real-Time Job Search:** Retrieves live job listings through the JSearch API and ranks them against candidate profiles.
- **Job Management:** Allows users to save jobs, explore recommendations, and navigate to original job application links.

## Recommendation Modes

| Mode | Description |
|---|---|
| Fast | Uses precomputed TF-IDF vectors for low-latency recommendations. |
| Content | Performs detailed resume-to-job matching using semantic and lexical similarity, skill overlap, and experience alignment. |
| Hybrid | Combines content-based recommendations with collaborative filtering signals. |
| Real-Time | Fetches live job listings through JSearch and ranks them against the candidate's resume. |
| Saved | Displays previously bookmarked job opportunities. |

## Recommendation Engine

### 1. Content-Based Ranking

The primary content-ranking algorithm combines four signals:

\[
S = 0.60S_{semantic} + 0.20S_{TF-IDF} + 0.15S_{skill} + 0.05S_{experience}
\]

| Component | Weight | Purpose |
|---|---:|---|
| Semantic Similarity | 60% | Captures contextual similarity using Sentence-BERT embeddings. |
| TF-IDF Similarity | 20% | Identifies lexical overlap between resumes and job descriptions. |
| Skill Overlap | 15% | Measures alignment between candidate skills and job requirements. |
| Experience Alignment | 5% | Adds an experience-based relevance signal. |

The Fast recommendation path skips resume embedding and skill extraction, using TF-IDF similarity to reduce computation and improve response time.

### 2. Collaborative Filtering

The collaborative recommendation engine learns from user interactions.

Interaction weights:

| Interaction | Weight |
|---|---:|
| Click | 1 |
| Save | 2 |
| Apply | 3 |

A user-item interaction matrix is constructed from these events. Item-item cosine similarity is then used to identify jobs related to opportunities the user has previously interacted with.

### 3. Hybrid Recommendation

Content-based and collaborative scores are normalized and combined:

\[
S_{hybrid} = 0.60S_{content} + 0.40S_{collaborative}
\]

This combines resume relevance with behavioral preferences to provide more personalized recommendations.

For new users without interaction history, the system has limited collaborative signals.

### 4. Real-Time Job Retrieval and Ranking

The real-time recommendation pipeline:

1. Accepts a job title or keyword and location.
2. Retrieves live listings through the JSearch API.
3. Processes job descriptions and candidate resume information.
4. Computes semantic and TF-IDF similarity.
5. Combines the two signals using a 70:30 weighting.
6. Ranks the retrieved listings and returns the results.

The displayed scores are relative ranking scores, not calibrated probabilities of getting a job.

---

## Architecture and Processing Pipeline

The system follows an offline preparation and online inference approach.

**Offline preparation:**

- Loads and preprocesses the job dataset.
- Generates Sentence-BERT embeddings for job descriptions in batches.
- Fits the TF-IDF vectorizer.
- Saves generated vectors, metadata, and model artifacts.

**Online inference:**

- Accepts resume text or uploaded resume content.
- Loads precomputed job representations.
- Generates resume representations when required.
- Calculates similarity and ranking scores.
- Returns ranked recommendations through FastAPI.

Precomputing job representations avoids repeatedly processing the entire job catalogue during recommendation requests.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React, Vite, Tailwind CSS, Axios |
| Backend | Python, FastAPI, Pydantic |
| NLP & ML | Sentence-Transformers, scikit-learn, NLTK, spaCy |
| LLM Integration | Google Gemini 2.5 Flash, Google Gen AI SDK |
| Data Processing | Pandas, NumPy, SciPy |
| Vectorization | TF-IDF, Sentence-BERT |
| Live Job Retrieval | JSearch API, RapidAPI |
| Authentication | OAuth2, JWT, Password Hashing |

## Repository Structure

```text
Real-Time-AI-Job-Recommender/
│
├── api.py
├── train.py
├── requirements.txt
│
├── src/
│   ├── recommend.py
│   ├── vectorize.py
│   ├── preprocess.py
│   ├── collaborative.py
│   ├── llm_parser.py
│   ├── llm_explainer.py
│   └── auth.py
│
├── frontend/
│   ├── package.json
│   └── src/
│
├── data/
│
└── artifacts/
```

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js and npm
- Google Gemini API key
- RapidAPI key for JSearch integration

### 1. Clone the Repository

```bash
git clone https://github.com/doracodes03/Real-Time-AI-Job-Recommender.git

cd Real-Time-AI-Job-Recommender
```

### 2. Set Up the Backend

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
JSEARCH_API_KEY=your_rapidapi_key
```

Never commit API keys or other credentials to the repository.

### 4. Prepare the Job Dataset

Download the dataset:

[Job Description Dataset — Kaggle](https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset)

Place the dataset at:

```text
data/job_descriptions.csv
```

Ensure the dataset contains the job description, title, experience, and skills fields expected by the preprocessing pipeline.

### 5. Generate Model Artifacts

Run the training and preprocessing script:

```bash
python train.py
```

This generates the TF-IDF vectorizer, job embeddings, and associated metadata required by the recommendation engine.

### 6. Start the Backend

```bash
uvicorn api:app --reload
```

Backend:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

### 7. Start the Frontend

Open another terminal:

```bash
cd frontend

npm install

npm run dev
```

Open the local URL displayed by Vite.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Backend health check |
| POST | `/recommend/fast` | Fast TF-IDF recommendations |
| POST | `/recommend/content` | Content-based recommendations |
| GET | `/recommend/collaborative/{user_id}` | Collaborative recommendations |
| POST | `/recommend/hybrid/{user_id}` | Hybrid recommendations |
| POST | `/recommend/realtime/{user_id}` | Real-time job search |
| POST | `/recommend/explain` | LLM-generated match explanations |
| GET | `/recommend/saved/{user_id}` | Retrieve saved jobs |
| POST | `/interaction` | Record user interactions |
| POST | `/register` | User registration |
| POST | `/login` | User authentication |
| GET | `/users/me` | Retrieve authenticated user |

For request parameters and response schemas, refer to the interactive Swagger documentation at `/docs`.

---

## Evaluation

The repository includes an evaluation helper for comparing recommendation approaches using Precision@5 and qualitative examples.

Evaluation considerations include:

- Relevance of the top-ranked job recommendations.
- Alignment between resume skills and job requirements.
- Differences between lexical and semantic retrieval.
- Impact of collaborative signals on personalized ranking.

Recommendation scores should be interpreted as ranking signals rather than guaranteed job suitability probabilities.

## Engineering Decisions and Limitations

- **Precomputed Job Embeddings:** Job-side representations are generated offline to avoid repeated vectorization during inference.
- **Batch Processing:** Job embeddings are generated in batches to manage memory consumption.
- **Fast Recommendation Path:** Uses TF-IDF similarity instead of the full semantic and skill-based pipeline to reduce computation.
- **LLM Fallback:** Resume parsing and explanation functions include fallback behavior when Gemini credentials are unavailable or output parsing fails.
- **Collaborative Cold Start:** New users have limited behavioral information, reducing the effectiveness of collaborative recommendations.
- **Local Interaction Storage:** Interaction events are persisted using CSV files, suitable for a prototype but not ideal for concurrent production workloads.
- **External API Dependency:** Real-time job retrieval depends on JSearch API availability, credentials, and usage quotas.

## Future Improvements

- Migrate interaction storage to PostgreSQL.
- Introduce automated tests for recommendation ranking and API endpoints.
- Add caching and more robust external API failure handling.
- Benchmark retrieval quality and end-to-end inference latency.
- Calibrate recommendation scores.
- Introduce a hosted deployment with production monitoring.

---

## Author

**Dorothy Biswas**

- GitHub: [@doracodes03](https://github.com/doracodes03)
- Repository: [Real-Time AI Job Recommender](https://github.com/doracodes03/Real-Time-AI-Job-Recommender)

---

*Building personalized, explainable, and latency-aware AI-powered job recommendations.*
