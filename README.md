# Movie Recommendation System

**A Python-based Movie Recommendation System using the MovieLens Latest-Small Dataset**

**GitHub Repository:** [SWE_Prime_413](https://github.com/Azizayddin/SWE_Prime_413)

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
- [2. Dataset Description and Preparation](#2-dataset-description-and-preparation)
- [3. System Architecture and Implementation](#3-system-architecture-and-implementation)
  - [3.1 Data Processing](#31-data-processing)
  - [3.2 Content-Based Filtering](#32-content-based-filtering)
  - [3.3 User-Based Collaborative Filtering](#33-user-based-collaborative-filtering)
  - [3.4 Popularity-Based Recommendation](#34-popularity-based-recommendation)
  - [3.5 Hybrid Recommendation](#35-hybrid-recommendation)
  - [3.6 Modern Approach: Two-Tower Model](#36-modern-approach-two-tower-model)
- [4. Cold-Start Strategy](#4-cold-start-strategy)
- [5. Evaluation Methodology and Results](#5-evaluation-methodology-and-results)
- [6. Ethical Analysis and Diversity](#6-ethical-analysis-and-diversity)
- [7. Production Considerations](#7-production-considerations)
- [8. Limitations](#8-limitations)
- [9. Future Work](#9-future-work)
- [10. Conclusion](#10-conclusion)
- [References](#references)

---

## Abstract

This project presents an offline Movie Recommendation System developed using Python and the MovieLens Latest-Small dataset.

Five recommendation approaches are implemented:

1. Content-Based Filtering
2. User-Based Collaborative Filtering
3. Popularity-Based Recommendation
4. Hybrid Recommendation
5. Two-Tower Neural Recommendation

The project also includes a PyTorch Two-Tower neural model, genre-feature preprocessing, a simulated cold-start strategy, popularity analysis, diversity analysis, and model evaluation.

The dataset contains 9,742 movies, 100,836 ratings, and 610 users.

The reported Collaborative Filtering evaluation results are:

| Metric | Result |
|---|---:|
| RMSE | 0.9764 |
| Precision@10 | 0.5551 |
| Recall@10 | 0.6829 |

The diversity experiment increased genre coverage from 9 to 13 genres in a simulated top-10 recommendation list.

This project is an offline prototype designed to demonstrate and compare different recommendation techniques.

---

## 1. Introduction

Movie recommendation systems help users discover films based on movie characteristics, user preferences, and rating patterns.

The main objective of this project is to develop and analyze different recommendation approaches using Python and real-world movie-rating data.

The system explores how content information, collaborative user behaviour, popularity, and hybrid techniques can be used to generate movie recommendations.

---

## 2. Dataset Description and Preparation

The project uses the **MovieLens Latest-Small** dataset provided by GroupLens Research.

### Dataset Statistics

| Dataset Element | Records |
|---|---:|
| Movies | 9,742 |
| Ratings | 100,836 |
| Users | 610 |
| Tags | 3,683 |
| External Links | 9,742 |
| Genre Labels | 19 |

### Main Dataset Files

- `movies.csv`: Movie IDs, titles, and genres.
- `ratings.csv`: User ratings and timestamps.
- `tags.csv`: User-generated movie tags.
- `links.csv`: External movie database identifiers.

### Data Preprocessing

The preprocessing workflow includes:

- Loading movie and rating data using Pandas.
- Checking missing values and dataset dimensions.
- Extracting movie genres.
- Converting genre labels into binary features using `MultiLabelBinarizer`.
- Saving the processed dataset as `movies_processed.csv`.

---

## 3. System Architecture and Implementation

The system implements four recommendation approaches.

### 3.1 Data Processing

Movie and rating data are loaded from CSV files. Movie genres are transformed into numerical features for content-based recommendations.

### 3.2 Content-Based Filtering

This approach recommends movies based on genre similarity.

- Uses multi-hot genre vectors.
- Calculates cosine similarity between movies.
- Excludes the selected movie from its own recommendation list.

### 3.3 User-Based Collaborative Filtering

This method uses similarities between users to generate recommendations.

- Creates a user-item rating matrix.
- Calculates user-user cosine similarity.
- Selects the five most similar users.
- Aggregates neighbour ratings to rank unseen movies.

### 3.4 Popularity-Based Recommendation

This approach ranks movies using a Bayesian weighted rating.

It considers:

- Average movie rating.
- Number of ratings.
- Overall dataset average.
- A minimum rating-count threshold based on the 60th percentile.

### 3.5 Hybrid Recommendation

The Hybrid model combines Content-Based and Collaborative Filtering scores.

The implemented formula is:

`Hybrid Score = 0.5 × Content Score + 0.5 × Collaborative Score`

This approach combines movie genre information with user rating behaviour.

---

### 3.6 Modern Approach: Two-Tower Model

To add a modern neural recommendation approach, the project includes a Two-Tower model implemented with PyTorch in `src/two_tower.py`.

The architecture contains separate user and movie towers. Each tower uses an embedding layer and a neural-network component to learn a dense representation for its entity. The recommendation score is calculated as the dot product between the user embedding and the movie embedding.

**Implementation configuration (as reported for this project):**

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Embedding dimension | 32 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Training epochs | 5 |
| Training objective | Mean Squared Error (MSE) loss |

The model is trained on MovieLens rating data to predict user ratings. For recommendation generation, it scores movies for a selected user, excludes movies already rated by that user, and ranks the remaining candidates to produce a top-N list.

**Results and reporting note:** The implementation successfully generated ranked top-N recommendations for a user. No numerical evaluation metrics for the Two-Tower model (such as RMSE, Precision@10, or Recall@10) were supplied with this update; therefore, the Collaborative Filtering metrics reported in Section 5 must not be attributed to the Two-Tower model. A controlled comparison using the same train/test split and candidate set remains future work.

## 4. Cold-Start Strategy

The project includes a simulated cold-start strategy for users without an existing rating history.

The experiment uses Comedy and Animation as example preferences.

Movies are filtered according to the selected genres and a minimum threshold of 10 ratings. The remaining movies are ranked by average rating and rating count.

This provides an initial recommendation method for new users.

---

## 5. Evaluation Methodology and Results

Collaborative Filtering is evaluated using an 80/20 train-test split with `random_state=42`.

The evaluation uses:

- Root Mean Squared Error (RMSE)
- Precision@10
- Recall@10

### Reported Results

| Metric | Result |
|---|---:|
| RMSE | 0.9764 |
| Precision@10 | 0.5551 |
| Recall@10 | 0.6829 |

**Note:** These are the results reported in the project documentation. Precision@10 and Recall@10 are calculated using held-out test interactions rather than the full catalogue of unseen movies.

---

## 6. Ethical Analysis and Diversity

The project examines popularity bias, genre diversity, privacy, and recommendation transparency.

### Popularity Bias

The analysis identifies highly rated and frequently rated movies, including:

- Forrest Gump (1994)
- The Shawshank Redemption (1994)
- Pulp Fiction (1994)

### Genre Diversity

A diversity-oriented recommendation experiment compares standard and diversity-based top-10 lists.

| Recommendation Strategy | Genre Coverage |
|---|---:|
| Standard Top-10 | 9 |
| Diversity-Oriented Top-10 | 13 |

The experiment demonstrates how genre-aware selection can increase the variety of recommended movies.

### Privacy and Transparency

The project discusses the importance of protecting user preferences and explaining why particular movies are recommended.

---

## 7. Production Considerations

Although the current project is an offline prototype, future production development could include:

- Recommendation caching.
- Precomputed similarity matrices.
- Database integration.
- Error logging and monitoring.
- Data validation.
- Performance optimization.
- Privacy controls.
- Recommendation explanations.

These are proposed improvements and are not implemented production features.

---

## 8. Limitations

The main limitations include:

- Content-Based Filtering uses genre information only.
- Collaborative Filtering is affected by data sparsity and cold start.
- Popularity-Based Recommendation may reinforce popularity bias.
- Hybrid recommendation uses fixed equal weights.
- Cold-start handling is simulated rather than implemented as a user interface.
- Ranking evaluation uses held-out test interactions instead of the full unseen-movie catalogue.
- No live deployment or user study is included.

---

## 9. Future Work

Potential improvements include:

- Adding movie descriptions, keywords, actors, and directors.
- Testing alternative collaborative filtering algorithms.
- Optimizing hybrid model weights.
- Implementing an interactive user onboarding interface.
- Improving full-catalog recommendation evaluation.
- Adding more diversity and novelty metrics.
- Developing a web-based recommendation application.

---

## 10. Conclusion

This project demonstrates five recommendation approaches using the MovieLens Latest-Small dataset, including a PyTorch Two-Tower neural model.

Content-Based Filtering, Collaborative Filtering, Popularity-Based Recommendation, Hybrid Recommendation, and the Two-Tower model provide different ways to generate movie suggestions.

The project also explores cold-start handling, popularity bias, genre diversity, and evaluation methodology.

The results provide a foundation for further development and experimentation with recommendation systems.

---

## References

1. Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4). https://doi.org/10.1145/2827872

2. GroupLens Research. (2018). *MovieLens Latest-Small Dataset*. https://grouplens.org/datasets/movielens/

3. Scikit-learn Documentation. https://scikit-learn.org/

4. Pandas Documentation. https://pandas.pydata.org/docs/
