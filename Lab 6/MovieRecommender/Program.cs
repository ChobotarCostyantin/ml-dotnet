using Microsoft.ML;
using Microsoft.ML.Trainers;
using MovieRecommender;

var rootDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "../../../"));
var trainingDataPath = Path.Combine(rootDir, "Data", "recommendation-ratings-train.csv");
var testDataPath = Path.Combine(rootDir, "Data", "recommendation-ratings-test.csv");
var modelPath = Path.Combine(rootDir, "Model", "MovieRecommenderModel.zip");

var mlContext = new MLContext();

var (trainingDataView, testDataView) = LoadData(mlContext);

var model = BuildAndTrainModel(mlContext, trainingDataView);

EvaluateModel(mlContext, testDataView, model);

UseModelForSinglePrediction(mlContext, model);

SaveModel(mlContext, trainingDataView.Schema, model);
return;


(IDataView training, IDataView test) LoadData(MLContext context)
{
    var trainingData = context.Data.LoadFromTextFile<MovieRating>(trainingDataPath, hasHeader: true, separatorChar: ',');
    var dataView = context.Data.LoadFromTextFile<MovieRating>(testDataPath, hasHeader: true, separatorChar: ',');
    
    return (trainingData, dataView);
}

ITransformer BuildAndTrainModel(MLContext context, IDataView dataView)
{
    var estimator = context.Transforms.Conversion.MapValueToKey(outputColumnName: "UserIdEncoded", inputColumnName: "UserId")
        .Append(context.Transforms.Conversion.MapValueToKey(outputColumnName: "MovieIdEncoded", inputColumnName: "MovieId"));

    var options = new MatrixFactorizationTrainer.Options
    {
        MatrixColumnIndexColumnName = "UserIdEncoded",
        MatrixRowIndexColumnName = "MovieIdEncoded",
        LabelColumnName = "Label",
        NumberOfIterations = 20,
        ApproximationRank = 100
    };

    var trainerEstimator = estimator.Append(context.Recommendation().Trainers.MatrixFactorization(options));

    Console.WriteLine("=============== Training the model ===============");
    ITransformer trainModel = trainerEstimator.Fit(dataView);
    return trainModel;
}

void EvaluateModel(MLContext context, IDataView dataView, ITransformer transformer)
{
    Console.WriteLine("=============== Evaluating the model ===============");
    
    var prediction = transformer.Transform(dataView);
    var metrics = context.Regression.Evaluate(prediction, labelColumnName: "Label", scoreColumnName: "Score");

    Console.WriteLine("Root Mean Squared Error : " + metrics.RootMeanSquaredError.ToString("0.####"));
    Console.WriteLine("RSquared: " + metrics.RSquared.ToString("0.####"));
    Console.WriteLine();
}

void UseModelForSinglePrediction(MLContext context, ITransformer transformer)
{
    Console.WriteLine("=============== Making a prediction ===============");
    
    var predictionEngine = context.Model.CreatePredictionEngine<MovieRating, MovieRatingPrediction>(transformer);

    var testInput = new MovieRating { UserId = 6, MovieId = 10 };
    var movieRatingPrediction = predictionEngine.Predict(testInput);

    Console.WriteLine(Math.Round(movieRatingPrediction.Score, 1) > 3.5
        ? $"Movie {testInput.MovieId} is recommended for user {testInput.UserId} (Predicted Score: {movieRatingPrediction.Score:F2})"
        : $"Movie {testInput.MovieId} is NOT recommended for user {testInput.UserId} (Predicted Score: {movieRatingPrediction.Score:F2})");
    Console.WriteLine();
}

void SaveModel(MLContext context, DataViewSchema trainingDataViewSchema, ITransformer transformer)
{
    Console.WriteLine("=============== Saving the model to a file ===============");
    context.Model.Save(transformer, trainingDataViewSchema, modelPath);
    Console.WriteLine($"Model saved to: {modelPath}");
}
