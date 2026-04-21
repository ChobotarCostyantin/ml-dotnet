using Microsoft.ML.Data;

namespace MovieRecommender;

public class MovieRating
{
    [LoadColumn(0)]
    public float UserId;

    [LoadColumn(1)]
    public float MovieId;

    [LoadColumn(2)]
    public float Label;
}

public class MovieRatingPrediction
{
    public float Label;
    public float Score;
}