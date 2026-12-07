# Movie Recommendation System – Model Analysis

## 1. Content-Based Filtering

### How It Works

The Content-Based Filtering model recommends movies based on similarities between movie features. In our project, movie genres are used to calculate cosine similarity.

### Main Problem

The current implementation mainly uses genre information. Movies with the same genres may receive very similar recommendations even if their stories, actors, or other characteristics are different.

### Proposed Solution

Additional movie features, such as movie descriptions, keywords, and actors, can be included to improve recommendation quality.

### Limitations of the Solution

Collecting and processing additional movie information requires more data storage and computational resources. Some movies may also have incomplete descriptions or metadata.

## 2. Collaborative Filtering

### How It Works

Collaborative Filtering uses user rating patterns to identify users with similar preferences and recommend movies based on their interests.

### Main Problems

- **Cold Start:** New users have no rating history, making personalized recommendations difficult.
- **Data Sparsity:** Most users rate only a small portion of available movies.
- **Scalability:** Calculating similarities between many users can become computationally expensive.

### Proposed Solutions

- A short onboarding survey can collect new users' favorite genres and movies.
- Similarity-based methods can identify users with comparable preferences.
- More efficient similarity calculations and optimized data storage can improve performance.

### Limitations of the Solutions

- Users may abandon the application if the onboarding survey is too long.
- Similarity-based recommendations may be unreliable when there is insufficient rating data.
- Optimization requires additional development and maintenance.

## 3. Popularity-Based Recommendation

### How It Works

The Popularity-Based model recommends movies using their average ratings and rating counts. Our implementation also uses a Bayesian weighted rating score.

### Main Problem

Popular movies may be recommended to almost everyone, regardless of individual preferences. This reduces personalization and limits the diversity of recommendations.

### Proposed Solution

Popularity scores can be combined with user preferences, genres, or viewing history.

### Limitations of the Solution

Adding personalization makes the system more complex and requires additional user data.

## 4. Hybrid Recommendation

### How It Works

The Hybrid model combines Content-Based and Collaborative Filtering approaches to generate recommendations.

### Main Problem

Combining multiple recommendation methods increases system complexity. Errors or limitations in individual models may also affect the final recommendations.

### Proposed Solution

The contribution of each model can be adjusted using validation results and user feedback.

### Limitations of the Solution

Finding suitable weights requires experimentation. The combined system may also require more computational resources.

## 5. Modern Approach: Two-Tower Model

### How It Works

The project adds a Two-Tower neural recommendation model implemented with PyTorch in `src/two_tower.py`. The architecture has separate user and movie towers. Each tower uses an embedding layer and a neural-network component to learn a dense vector representation for its entity.

The model calculates a recommendation score using the dot product of the user embedding and the movie embedding. It is trained on MovieLens rating data to predict user ratings, using Mean Squared Error (MSE) as the loss function.

### Implementation Configuration

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Embedding dimension | 32 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Epochs | 5 |
| Loss function | Mean Squared Error (MSE) |

### Recommendation Output

For a selected user, the model scores candidate movies, excludes movies that the user has already rated, and ranks the remaining movies by predicted dot-product score to produce a top-N recommendation list. The project update reports that this recommendation-generation workflow runs successfully.

### Challenges and Limitations

- **Cold start:** ID-based user and movie embeddings require learned representations. A completely new user or movie may not have a trained embedding.
- **Interaction dependence:** The model learns from historical user-movie ratings. Sparse histories can limit the quality of learned representations.
- **Limited item features:** The described implementation learns movie representations from movie IDs; it does not report incorporating genres, descriptions, actors, or other movie metadata into the tower.
- **Training and tuning:** Five epochs and the stated learning rate are the reported configuration, but no hyperparameter search or convergence analysis was supplied.
- **Evaluation gap:** No Two-Tower-specific RMSE, Precision@10, Recall@10, or full-catalog ranking results were provided. The existing Collaborative Filtering metrics must not be presented as Two-Tower results.

### Proposed Improvements and Trade-offs

- Compare the model with the existing baselines using the same train/test split and candidate-generation protocol. This improves fairness of comparison but requires a consistent evaluation pipeline.
- Add movie metadata features to the item tower and suitable onboarding or content-based fallback for new users. This may improve cold-start handling, but increases feature engineering and maintenance.
- Tune embedding size, learning rate, and training duration on a validation set. This may improve quality but adds training cost and risks overfitting if validation is not handled carefully.
- Monitor ranking quality, latency, and embedding freshness if the model is later served in production. These are proposed practices; the current project remains an offline prototype.

## 6. Cold Start Problem

### What Is Cold Start?

Cold Start occurs when the recommendation system does not have enough information about a new user or a new movie to generate reliable personalized recommendations.

### Example in Our Project

When a new user joins the Movie Recommendation System, there are no previous ratings available. Therefore, Collaborative Filtering cannot identify similar users or understand the user's preferences.

### Proposed Solution

We implemented a simple onboarding preference simulation in `src/cold_start.py`.

The simulated new user selects favorite genres, such as Comedy and Animation. The system then finds movies matching at least one of these genres and ranks them using average ratings and rating counts.

Popularity-Based recommendations can also be used until enough user rating data is collected.

### Limitations

- A long survey may discourage users from completing registration.
- Users may select preferences that do not fully represent their interests.
- Popularity-Based recommendations are less personalized.
- The current implementation simulates user preferences; it does not include a real registration or survey interface.
- The system still needs time to collect enough user interactions.

## 7. Ethical Issues in Recommendation Systems

Recommendation systems can create ethical challenges that affect user experience, fairness, and content diversity.

### 6.1 Filter Bubble

**Problem:**

Users may continuously receive recommendations similar to movies they have already watched or liked. This can reduce content diversity and limit exposure to different genres.

**Proposed Solution:**

The system can occasionally recommend movies from different genres and introduce a diversity factor into the recommendation process.

**Limitation:**

Some users may dislike recommendations that do not match their interests.

### 6.2 Popularity Bias

**Problem:**

Popular movies may receive more recommendations simply because they already have many ratings. Less popular movies may remain undiscovered.

**Proposed Solution:**

The system can balance popularity-based recommendations with personalized recommendations and include less popular but relevant movies.

**Limitation:**

Increasing diversity may sometimes reduce the average relevance of recommendations.

### 6.3 User Privacy

**Problem:**

Recommendation systems use user ratings and interaction histories. Collecting and storing this information can create privacy risks.

**Proposed Solution:**

The system should collect only necessary information, protect stored user data, and provide clear information about how user data is used.

**Limitation:**

Privacy protection requires additional security measures, maintenance, and responsible data management.

### 6.4 Transparency

**Problem:**

Users may not understand why a particular movie is recommended to them.

**Proposed Solution:**

The application can display short explanations such as "Recommended because you liked animated movies" or "Popular among users with similar preferences."

**Limitation:**

Generating clear and accurate explanations can be difficult when multiple recommendation models are combined.

## 8. Ethical Analysis: Experimental Results

### 7.1 Popularity Bias Results

The analysis identified the ten most rated movies in the MovieLens dataset.

The three most rated movies were:

- Forrest Gump (1994): 329 ratings.
- The Shawshank Redemption (1994): 317 ratings.
- Pulp Fiction (1994): 307 ratings.

These results show that some movies receive significantly more user interactions than others.

The popularity analysis highlights the risk that recommendation systems may favor already popular movies.

The visualization is saved as `ethical_analysis.png`.

### 7.2 Diversity Improvement Results

We simulated a user who prefers Comedy and Animation movies.

Two recommendation lists were compared:

- Standard recommendations: 9 different genres.
- Diversity-oriented recommendations: 13 different genres.

The diversity-oriented approach increased the number of represented genres by 4.

This demonstrates that a simple diversity-oriented selection strategy can increase genre coverage in the recommendation list.

### 7.3 Limitations of the Experiment

This experiment uses movie genres as a simple measure of recommendation diversity.

It does not directly measure long-term filter bubble effects or actual user satisfaction.

The diversity-oriented approach also does not guarantee that users will prefer the resulting recommendations.

Further experiments with real user interactions would be necessary to evaluate the long-term effects of recommendation diversity.

## 9. Production Environment: Challenges and Solutions

A recommendation system in a production environment must provide recommendations quickly, handle multiple users, and maintain reliable performance.

### 8.1 Slow Response Time

**Problem:**

Calculating similarities between users or movies can become slow when the dataset grows. This may increase response time and negatively affect user experience.

**Proposed Solutions:**

- Precompute movie similarities instead of calculating them for every request.
- Store frequently requested recommendations in a cache.
- Optimize database queries and data processing operations.

**Limitations:**

Precomputing recommendations requires additional storage and periodic updates. Cached results may also become outdated when user preferences change.

### 8.2 Scalability

**Problem:**

As the number of users, movies, and ratings increases, the system requires more computational resources.

**Proposed Solutions:**

- Use efficient data structures and optimized algorithms.
- Process large datasets in batches.
- Scale the application infrastructure when necessary.

**Limitations:**

Additional infrastructure can increase operational costs and system complexity.

### 8.3 Data Quality

**Problem:**

Incomplete, incorrect, or outdated ratings and movie information can reduce recommendation quality.

**Proposed Solutions:**

- Validate incoming data.
- Detect missing and duplicate records.
- Update movie information and rating data regularly.

**Limitations:**

Data validation and maintenance require continuous effort and additional processing.

### 8.4 Reliability and Availability

**Problem:**

The recommendation service may become unavailable because of server failures, software errors, or infrastructure problems.

**Proposed Solutions:**

- Monitor application errors and service availability.
- Use logging to investigate failures.
- Provide a Popularity-Based fallback when personalized recommendations cannot be generated.

**Limitations:**

Monitoring and fallback mechanisms require additional development and maintenance.

## 10. Production Monitoring and Evaluation

After deployment, the recommendation system should be monitored continuously.

### 9.1 Machine Learning Metrics

The following metrics can be used to evaluate recommendation quality:

- **RMSE:** Measures the difference between predicted and actual ratings.
- **Precision@10:** Measures the proportion of relevant movies among the top 10 recommendations.
- **Recall@10:** Measures how many relevant movies are included in the top 10 recommendations.

Our current evaluation results for the Collaborative Filtering model are:

| Metric | Result |
|---|---:|
| RMSE | 0.9764 |
| Precision@10 | 0.5551 |
| Recall@10 | 0.6829 |

The evaluation uses an 80% training and 20% testing split.

**Evaluation Limitation:**

Precision@10 and Recall@10 are calculated by ranking the held-out test interactions for each user, rather than ranking the entire catalog of unseen movies. Therefore, these results represent a limited candidate-set evaluation and should not be interpreted as full-catalog recommendation performance.

### 9.2 Business Metrics

Machine learning metrics alone do not show whether users find the application valuable. Business metrics are also important.

Examples include:

- **Click-Through Rate (CTR):** Percentage of recommendations clicked by users.
- **User Engagement:** How frequently users interact with the recommendation system.
- **Retention Rate:** Percentage of users who return to the application.
- **Conversion Rate:** Percentage of users who take a desired action, such as watching a recommended movie.

These metrics would require real user interaction data, which is not currently available in our offline MovieLens experiment.

### 9.3 System Performance Metrics

The production system should also monitor:

- Average response time.
- Error rate.
- Service availability.
- CPU and memory usage.

Monitoring these metrics helps identify performance problems and maintain a reliable recommendation service.

### 9.4 Monitoring Limitations

Offline evaluation cannot fully predict real-world user behavior. A model with good RMSE may not necessarily increase user engagement or retention.

Business metrics require real user interaction data. Production monitoring also requires logging, infrastructure, and continuous maintenance.

The production monitoring methods described in this section are proposed practices; a live production deployment has not been implemented in this project.

## 11. Conclusion

This project implements five recommendation approaches, including the Two-Tower neural model: Content-Based Filtering, Collaborative Filtering, Popularity-Based Recommendation, and Hybrid Recommendation.

It also includes a Cold Start simulation and an ethical analysis of popularity bias and recommendation diversity.

The evaluation results provide an initial assessment of the Collaborative Filtering model. The project further discusses production challenges, monitoring metrics, ethical concerns, and possible improvements.

Although the current implementation is an offline prototype rather than a deployed production service, it provides a foundation for understanding the development, evaluation, and responsible operation of recommendation systems.