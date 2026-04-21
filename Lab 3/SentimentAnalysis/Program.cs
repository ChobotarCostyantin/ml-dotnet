using Microsoft.ML;
using SentimentAnalysis;
using static Microsoft.ML.DataOperationsCatalog;

var dataPath = Path.Combine(Environment.CurrentDirectory, "Data", "yelp_labelled.txt");

var mlContext = new MLContext();

var splitDataView = LoadData(mlContext);
var model = BuildAndTrainModel(mlContext, splitDataView.TrainSet);

Evaluate(mlContext, model, splitDataView.TestSet);
UseModelWithSingleItem(mlContext, model);
UseModelWithBatchItems(mlContext, model);
return;

TrainTestData LoadData(MLContext context)
{
    var dataView = context.Data.LoadFromTextFile<SentimentData>(dataPath, hasHeader: false);
    
    var trainTestData = context.Data.TrainTestSplit(dataView, testFraction: 0.2);
    return trainTestData;
}

ITransformer BuildAndTrainModel(MLContext context, IDataView splitTrainSet)
{
    var estimator = context.Transforms.Text.FeaturizeText(outputColumnName: "Features", inputColumnName: nameof(SentimentData.SentimentText))
        .Append(context.BinaryClassification.Trainers.SdcaLogisticRegression(labelColumnName: "Label", featureColumnName: "Features"));

    Console.WriteLine("=============== Create and Train the Model ===============");
    var chain = estimator.Fit(splitTrainSet);
    Console.WriteLine("=============== End of training ===============");
    Console.WriteLine();

    return chain;
}

void Evaluate(MLContext context, ITransformer transformer, IDataView splitTestSet)
{
    Console.WriteLine("=============== Evaluating Model accuracy with Test data ===============");
    
    var predictions = transformer.Transform(splitTestSet);
    var metrics = context.BinaryClassification.Evaluate(predictions);

    Console.WriteLine();
    Console.WriteLine("Model quality metrics evaluation");
    Console.WriteLine("--------------------------------");
    Console.WriteLine($"Accuracy: {metrics.Accuracy:P2}");
    Console.WriteLine($"Auc: {metrics.AreaUnderRocCurve:P2}");
    Console.WriteLine($"F1Score: {metrics.F1Score:P2}");
    Console.WriteLine("=============== End of model evaluation ===============");
    Console.WriteLine();
}

void UseModelWithSingleItem(MLContext context, ITransformer transformer)
{
    var predictionFunction = context.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(transformer);

    var sampleStatement = new SentimentData
    {
        SentimentText = "This was a very bad steak"
    };

    var resultPrediction = predictionFunction.Predict(sampleStatement);

    Console.WriteLine("=============== Prediction Test of model with a single sample ===============");
    Console.WriteLine($"Sentiment: {resultPrediction.SentimentText} | Prediction: {(Convert.ToBoolean(resultPrediction.Prediction) ? "Positive" : "Negative")} | Probability: {resultPrediction.Probability:F4}");
    Console.WriteLine("=============== End of Predictions ===============");
    Console.WriteLine();
}

void UseModelWithBatchItems(MLContext context, ITransformer transformer)
{
    IEnumerable<SentimentData> sentiments =
    [
        new() { SentimentText = "This was a horrible meal" },
        new() { SentimentText = "I love this spaghetti." }
    ];

    var batchComments = context.Data.LoadFromEnumerable(sentiments);
    var predictions = transformer.Transform(batchComments);

    var predictedResults = context.Data.CreateEnumerable<SentimentPrediction>(predictions, reuseRowObject: false);

    Console.WriteLine("=============== Prediction Test of loaded model with multiple samples ===============");
    foreach (var prediction in predictedResults)
    {
        Console.WriteLine($"Sentiment: {prediction.SentimentText} | Prediction: {(Convert.ToBoolean(prediction.Prediction) ? "Positive" : "Negative")} | Probability: {prediction.Probability:F4}");
    }
    Console.WriteLine("=============== End of predictions ===============");
}
